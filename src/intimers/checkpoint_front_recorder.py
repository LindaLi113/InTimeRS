"""Memory-bounded reporting-front checkpoints for high-budget experiments.

The full front-evolution recorder is intentionally exhaustive: it persists one
event per paired train/validation subset evaluation and can replay every archive
transition.  That contract is useful for diagnostic cells but is unnecessarily
large for a 700k-evaluation comparison matrix.  This module implements the same
observer interface while retaining only the active train archive and the common
budget checkpoints needed for validation-only output selection.

The recorder never changes the search state and never receives test data.
Initialization evaluations are accounted for separately from evaluations;
checkpoint fractions are defined over the evaluation budget.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pyroaring import BitMap

try:
    from .experiment_contracts import SearchLedgerSnapshot
    from .front_evolution import (
        CATALOG_SNAPSHOT_ENCODING,
        CATALOG_STRONG_HASH_SEMANTICS,
        ExactCoordinate,
        FrontEvolutionRecorder,
        FrontRecorderConfig,
        SOLUTION_CATALOG_FILENAME,
        SOLUTION_CATALOG_SCHEMA,
        TRAIN,
        VALIDATION,
        _canonical_json,
        _coordinate_from_payload,
        _coverage_indices,
        _json_scalar,
        _member_set_fingerprint,
        _nondominated_coordinates,
        _objective_record,
        _positive_set,
        _sha256_file,
        _sha256_json,
        effective_rule_pool_sha256,
    )
except ImportError:
    from experiment_contracts import SearchLedgerSnapshot
    from front_evolution import (
        CATALOG_SNAPSHOT_ENCODING,
        CATALOG_STRONG_HASH_SEMANTICS,
        ExactCoordinate,
        FrontEvolutionRecorder,
        FrontRecorderConfig,
        SOLUTION_CATALOG_FILENAME,
        SOLUTION_CATALOG_SCHEMA,
        TRAIN,
        VALIDATION,
        _canonical_json,
        _coordinate_from_payload,
        _coverage_indices,
        _json_scalar,
        _member_set_fingerprint,
        _nondominated_coordinates,
        _objective_record,
        _positive_set,
        _sha256_file,
        _sha256_json,
        effective_rule_pool_sha256,
    )


SCHEMA_VERSION = 1
RECORDING_MODE = "checkpoint_only"
PHASES = ("initialization", "child")


def _encode_snapshots(
    snapshots: Sequence[Mapping[str, Any]],
) -> Tuple[np.ndarray, np.ndarray]:
    chunks = [
        _canonical_json(snapshot).encode("utf-8")
        for snapshot in snapshots
    ]
    offsets = [0]
    for chunk in chunks:
        offsets.append(offsets[-1] + len(chunk))
    payload = b"".join(chunks)
    return (
        np.frombuffer(payload, dtype=np.uint8).copy(),
        np.asarray(offsets, dtype=np.int64),
    )


class CheckpointFrontRecorder:
    """Maintain a reporting archive and persist only common checkpoints.

    Strictly dominated train coordinates can be discarded permanently from a
    nondominated reporting archive: any later coordinate that removes their
    dominator also dominates them by transitivity.  Objective ties retain every
    distinct rule-set member because tied train points may project to different
    validation coordinates.
    """

    def __init__(
        self,
        config: FrontRecorderConfig,
        *,
        train_positive_indices: Any,
        validation_positive_indices: Any,
        rule_ids: Sequence[Any],
        resume: bool = False,
        resume_replay_from_start: bool = False,
        fsync_each_event: bool = False,
    ) -> None:
        del resume_replay_from_start, fsync_each_event
        if resume:
            raise ValueError("checkpoint-only recording does not support resume")
        if config.evaluation_budget is None:
            raise ValueError(
                "checkpoint-only recording requires a evaluation budget"
            )
        self.config = config
        self.rule_ids = tuple(
            _json_scalar(value, field_name=f"rule_ids[{index}]")
            for index, value in enumerate(rule_ids)
        )
        if not self.rule_ids:
            raise ValueError("rule_ids must not be empty")
        if effective_rule_pool_sha256(self.rule_ids) != (
            config.effective_rule_pool_sha256
        ):
            raise ValueError(
                "effective_rule_pool_sha256 does not match the ordered rule_ids"
            )

        self.train_positives = _positive_set(
            train_positive_indices,
            split=TRAIN,
            split_size=config.train_size,
        )
        self.validation_positives = _positive_set(
            validation_positive_indices,
            split=VALIDATION,
            split_size=config.validation_size,
        )
        self._positive_bitmaps = {
            TRAIN: BitMap(self.train_positives),
            VALIDATION: BitMap(self.validation_positives),
        }
        self._split_sizes = {
            TRAIN: int(config.train_size),
            VALIDATION: int(config.validation_size),
        }
        self._split_hashes = {
            TRAIN: str(config.train_split_sha256),
            VALIDATION: str(config.validation_split_sha256),
        }

        # Only active train-archive records retain their full payload.  The
        # global seen set stores compact 32-byte digests for ledger accounting.
        self._active_groups: Dict[ExactCoordinate, set[str]] = {}
        self._active_records: Dict[str, Dict[str, Any]] = {}
        self._checkpoint_records: Dict[str, Dict[str, Any]] = {}
        self._seen_solution_digests: set[bytes] = set()
        self._initialization_evaluations = 0
        self._number_of_evaluations = 0
        self._observer_recording_time_s = 0.0
        self._finalized = False
        self._snapshots_by_target: Dict[int, Dict[str, Any]] = {}

        self.config.run_dir.mkdir(parents=True, exist_ok=True)
        self._checkpoints_path = self.config.run_dir / "front_checkpoints.npz"
        self._catalog_path = self.config.run_dir / SOLUTION_CATALOG_FILENAME
        self._integrity_path = self.config.run_dir / "checkpoint_integrity.json"
        if (
            self._checkpoints_path.exists()
            or self._catalog_path.exists()
            or self._integrity_path.exists()
        ):
            raise RuntimeError("checkpoint-only artifacts already exist")

        self.recorder_code_sha256 = _sha256_file(Path(__file__).resolve())
        self.run_fingerprint = _sha256_json(
            {
                "schema": "checkpoint-front-recorder-run-v1",
                "recording_mode": RECORDING_MODE,
                "run_id": config.run_id,
                "method_id": config.method_id,
                "backend_method_id": config.backend_method_id,
                "dataset_id": config.dataset_id,
                "trial_id": config.trial_id,
                "effective_rule_pool_sha256": config.effective_rule_pool_sha256,
                "run_spec_sha256": config.run_spec_sha256,
                "evaluation_budget": config.evaluation_budget,
                "checkpoint_fractions": list(config.checkpoint_fractions),
                "recorder_code_sha256": self.recorder_code_sha256,
            }
        )

    @property
    def paired_evaluations(self) -> int:
        return self._initialization_evaluations + self._number_of_evaluations

    @property
    def initialization_evaluations(self) -> int:
        return self._initialization_evaluations

    @property
    def number_of_evaluations(self) -> int:
        return self._number_of_evaluations

    @property
    def unique_subset_bitvectors(self) -> int:
        return len(self._seen_solution_digests)

    @property
    def duplicate_evaluations(self) -> int:
        return self.paired_evaluations - self.unique_subset_bitvectors

    @property
    def observer_recording_time_s(self) -> float:
        return float(self._observer_recording_time_s)

    @property
    def active_archive_member_count(self) -> int:
        return int(sum(len(members) for members in self._active_groups.values()))

    @property
    def events(self) -> Tuple[Mapping[str, Any], ...]:
        return ()

    def search_ledger_snapshot(self) -> SearchLedgerSnapshot:
        return SearchLedgerSnapshot(
            attempted_proposals_cumulative=int(self._number_of_evaluations),
            paired_subset_evaluations_cumulative=int(self.paired_evaluations),
            train_objective_calls_cumulative=int(self.paired_evaluations),
            validation_objective_calls_cumulative=int(self.paired_evaluations),
            unique_subset_bitvectors_cumulative=int(
                self.unique_subset_bitvectors
            ),
            cache_hits_cumulative=0,
            duplicate_evaluations_cumulative=int(self.duplicate_evaluations),
            initialization_evaluations_cumulative=int(
                self._initialization_evaluations
            ),
            number_of_evaluations_cumulative=int(self._number_of_evaluations),
        )

    def _normalise_solution(self, solution: Any) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        array = np.asarray(solution, dtype=float).reshape(-1)
        n_rules = len(self.rule_ids)
        if len(array) not in (n_rules, n_rules + 2):
            raise ValueError(
                "solution must contain n_rules decisions, optionally followed "
                "by stored train precision/recall"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("solution must contain only finite values")
        decisions = array[:n_rules]
        if not np.all((decisions == 0.0) | (decisions == 1.0)):
            raise ValueError("rule-selection decisions must be binary")
        stored_train = array[n_rules:] if len(array) == n_rules + 2 else None
        return decisions.astype(np.uint8), stored_train

    def _solution_digest(self, bits: np.ndarray) -> bytes:
        packed = np.packbits(bits, bitorder="little").tobytes()
        digest = hashlib.sha256()
        digest.update(b"ruleset-v1\0")
        digest.update(self.config.effective_rule_pool_sha256.encode("ascii"))
        digest.update(b"\0")
        digest.update(str(len(bits)).encode("ascii"))
        digest.update(b"\0")
        digest.update(packed)
        return digest.digest()

    def _make_solution_record(
        self,
        solution: Any,
        train_coverage: Any,
        validation_coverage: Any,
    ) -> Tuple[Dict[str, Any], bytes]:
        bits, stored_train = self._normalise_solution(solution)
        train_indices = _coverage_indices(
            train_coverage,
            split=TRAIN,
            split_size=self.config.train_size,
        )
        validation_indices = _coverage_indices(
            validation_coverage,
            split=VALIDATION,
            split_size=self.config.validation_size,
        )
        objectives = {
            TRAIN: _objective_record(
                train_indices,
                self._positive_bitmaps[TRAIN]
                if isinstance(train_indices, BitMap)
                else self.train_positives,
                self.config.train_size,
            ),
            VALIDATION: _objective_record(
                validation_indices,
                self._positive_bitmaps[VALIDATION]
                if isinstance(validation_indices, BitMap)
                else self.validation_positives,
                self.config.validation_size,
            ),
        }
        if stored_train is not None and not np.allclose(
            stored_train,
            [objectives[TRAIN]["precision"], objectives[TRAIN]["recall"]],
            rtol=1e-10,
            atol=1e-12,
        ):
            raise ValueError(
                "stored train precision/recall do not match train coverage"
            )
        selected_indices = np.flatnonzero(bits).astype(int).tolist()
        packed = np.packbits(bits, bitorder="little").tobytes()
        solution_digest = self._solution_digest(bits)
        solution_id = solution_digest.hex()
        return (
            {
                "solution_id": solution_id,
                "packed_rule_vector_hex": packed.hex(),
                "selected_rule_indices": selected_indices,
                "selected_rule_ids": [
                    self.rule_ids[index] for index in selected_indices
                ],
                "rule_count": int(len(selected_indices)),
                "objectives": objectives,
            },
            solution_digest,
        )

    @staticmethod
    def _record_coordinate(
        record: Mapping[str, Any], split: str
    ) -> ExactCoordinate:
        return _coordinate_from_payload(record["objectives"][split])

    def _insert_train_archive(self, record: Dict[str, Any]) -> None:
        coordinate = self._record_coordinate(record, TRAIN)
        solution_id = str(record["solution_id"])
        tied = self._active_groups.get(coordinate)
        if tied is not None:
            tied.add(solution_id)
            self._active_records[solution_id] = record
            return
        if any(
            existing.dominates(coordinate)
            for existing in self._active_groups
        ):
            return
        removed = [
            existing
            for existing in self._active_groups
            if coordinate.dominates(existing)
        ]
        for existing in removed:
            for member_id in self._active_groups.pop(existing):
                self._active_records.pop(member_id, None)
        self._active_groups[coordinate] = {solution_id}
        self._active_records[solution_id] = record

    def _point_payload(
        self,
        *,
        split: str,
        coordinate: ExactCoordinate,
        member_ids: Iterable[str],
        include_records: bool = True,
    ) -> Dict[str, Any]:
        ordered_ids = tuple(sorted(set(member_ids)))
        if not ordered_ids:
            raise ValueError("front coordinates must retain at least one member")
        representative = min(
            ordered_ids,
            key=lambda sid: (self._active_records[sid]["rule_count"], sid),
        )
        representative_record = self._active_records[representative]
        objective = representative_record["objectives"][split]
        member_records = [self._active_records[sid] for sid in ordered_ids]
        payload = {
            "coordinate_id": coordinate.coordinate_id(
                dataset_id=self.config.dataset_id,
                trial_id=self.config.trial_id,
                split=split,
                split_sha256=self._split_hashes[split],
            ),
            **coordinate.objective_payload(),
            "representative_solution_id": representative,
            "representative_true_positive_count": int(
                objective["true_positive_count"]
            ),
            "representative_false_positive_count": int(
                objective["false_positive_count"]
            ),
            "positive_count": int(objective["positive_count"]),
            "negative_count": int(objective["negative_count"]),
            "rule_count_of_representative": int(
                representative_record["rule_count"]
            ),
            "multiplicity": int(len(ordered_ids)),
            "member_solution_ids": list(ordered_ids),
            "member_set_fingerprint": _member_set_fingerprint(member_records),
        }
        if include_records:
            payload["member_records"] = member_records
        return payload

    def _front_payloads(
        self, *, include_records: bool = True
    ) -> Dict[str, List[Dict[str, Any]]]:
        train_points = [
            self._point_payload(
                split=TRAIN,
                coordinate=coordinate,
                member_ids=self._active_groups[coordinate],
                include_records=include_records,
            )
            for coordinate in sorted(self._active_groups)
        ]
        validation_groups: Dict[ExactCoordinate, set[str]] = {}
        for member_ids in self._active_groups.values():
            for solution_id in member_ids:
                coordinate = self._record_coordinate(
                    self._active_records[solution_id], VALIDATION
                )
                validation_groups.setdefault(coordinate, set()).add(solution_id)
        validation_front = _nondominated_coordinates(validation_groups)
        validation_points = [
            self._point_payload(
                split=VALIDATION,
                coordinate=coordinate,
                member_ids=validation_groups[coordinate],
                include_records=include_records,
            )
            for coordinate in validation_front
        ]
        return {TRAIN: train_points, VALIDATION: validation_points}

    def current_snapshot(self) -> Dict[str, Any]:
        fronts = self._front_payloads(include_records=True)
        return {
            "schema_version": SCHEMA_VERSION,
            "recording_mode": RECORDING_MODE,
            "evaluation_index": int(self.paired_evaluations),
            "initialization_evaluations": int(self._initialization_evaluations),
            "number_of_evaluations": int(self._number_of_evaluations),
            TRAIN: fronts[TRAIN],
            VALIDATION: fronts[VALIDATION],
        }

    def _compact_checkpoint_snapshot(self) -> Dict[str, Any]:
        fronts = self._front_payloads(include_records=False)
        member_ids = {
            str(solution_id)
            for split in (TRAIN, VALIDATION)
            for point in fronts[split]
            for solution_id in point["member_solution_ids"]
        }
        for solution_id in member_ids:
            self._checkpoint_records.setdefault(
                solution_id, self._active_records[solution_id]
            )
        return {
            "schema_version": SCHEMA_VERSION,
            "recording_mode": RECORDING_MODE,
            "evaluation_index": int(self.paired_evaluations),
            "initialization_evaluations": int(self._initialization_evaluations),
            "number_of_evaluations": int(self._number_of_evaluations),
            TRAIN: fronts[TRAIN],
            VALIDATION: fronts[VALIDATION],
        }

    def _checkpoint_child_targets(self) -> Tuple[int, ...]:
        budget = int(self.config.evaluation_budget)
        targets = []
        for fraction_value in self.config.checkpoint_fractions:
            fraction = Fraction(str(float(fraction_value)))
            targets.append(
                (fraction.numerator * budget) // fraction.denominator
            )
        return tuple(targets)

    def _capture_reached_targets(self) -> None:
        for target in self._checkpoint_child_targets():
            if target > self._number_of_evaluations:
                break
            if target not in self._snapshots_by_target:
                self._snapshots_by_target[target] = (
                    self._compact_checkpoint_snapshot()
                )

    def record_evaluation(
        self,
        solution: Any,
        train_coverage: Any,
        validation_coverage: Any,
        *,
        native_event_index: int,
        native_event_type: str,
        within_native_event_evaluation_offset: int,
        phase: str,
    ) -> int:
        del native_event_type
        started = time.perf_counter()
        try:
            if self._finalized:
                raise RuntimeError("cannot record after finalize")
            if phase not in PHASES:
                raise ValueError(f"phase must be one of {PHASES}")
            if native_event_index < 0:
                raise ValueError("native_event_index must be non-negative")
            if within_native_event_evaluation_offset <= 0:
                raise ValueError(
                    "within_native_event_evaluation_offset must be positive"
                )
            if phase == "child" and 0 not in self._snapshots_by_target:
                self._capture_reached_targets()
            if (
                phase == "child"
                and self._number_of_evaluations
                >= int(self.config.evaluation_budget)
            ):
                raise RuntimeError("evaluation budget exceeded")

            record, digest = self._make_solution_record(
                solution, train_coverage, validation_coverage
            )
            self._seen_solution_digests.add(digest)
            self._insert_train_archive(record)
            if phase == "initialization":
                self._initialization_evaluations += 1
            else:
                self._number_of_evaluations += 1
                self._capture_reached_targets()
            return int(self.paired_evaluations)
        finally:
            self._observer_recording_time_s += time.perf_counter() - started

    def record_batch(
        self,
        solutions: Any,
        coverages: Sequence[Any],
        *,
        native_event_index: int,
        native_event_type: str,
        phase: str,
    ) -> Tuple[int, ...]:
        matrix = np.asarray(solutions, dtype=float)
        if matrix.ndim != 2:
            raise ValueError("solutions must be a two-dimensional matrix")
        if len(matrix) != len(coverages):
            raise ValueError("solutions and coverages must align")
        indices: List[int] = []
        for offset, (solution, coverage_pair) in enumerate(
            zip(matrix, coverages), start=1
        ):
            if (
                isinstance(coverage_pair, (str, bytes))
                or not isinstance(coverage_pair, Sequence)
                or len(coverage_pair) != 2
            ):
                raise ValueError(
                    "each coverage entry must be a (train, validation) pair"
                )
            indices.append(
                self.record_evaluation(
                    solution,
                    coverage_pair[0],
                    coverage_pair[1],
                    native_event_index=native_event_index,
                    native_event_type=native_event_type,
                    within_native_event_evaluation_offset=offset,
                    phase=phase,
                )
            )
        if phase == "initialization":
            self._capture_reached_targets()
        return tuple(indices)

    def finalize(self) -> Dict[str, Any]:
        if self._finalized:
            return self._artifact_paths()
        self._capture_reached_targets()
        targets = self._checkpoint_child_targets()
        if not self._snapshots_by_target:
            self._snapshots_by_target[0] = self._compact_checkpoint_snapshot()

        rows: List[Dict[str, Any]] = []
        snapshots: List[Dict[str, Any]] = []
        previous_source: Optional[int] = None
        available_targets = sorted(self._snapshots_by_target)
        for checkpoint_index, (fraction_value, target) in enumerate(
            zip(self.config.checkpoint_fractions, targets)
        ):
            source_target = max(
                candidate
                for candidate in available_targets
                if candidate <= min(target, self._number_of_evaluations)
            )
            snapshot = json.loads(
                _canonical_json(self._snapshots_by_target[source_target])
            )
            snapshots.append(snapshot)
            source = int(snapshot["evaluation_index"])
            rows.append(
                {
                    "checkpoint_index": int(checkpoint_index),
                    "budget_fraction": float(fraction_value),
                    "target_evaluations": int(
                        self._initialization_evaluations + target
                    ),
                    "source_event_index": source,
                    "source_paired_evaluations": source,
                    "carried_forward": bool(
                        checkpoint_index > 0
                        and (
                            target > self._number_of_evaluations
                            or source == previous_source
                        )
                    ),
                }
            )
            previous_source = source

        catalog_solution_ids = sorted(self._checkpoint_records)
        catalog_records = [
            self._checkpoint_records[solution_id]
            for solution_id in catalog_solution_ids
        ]
        catalog_indices = {
            solution_id: index
            for index, solution_id in enumerate(catalog_solution_ids)
        }
        catalog_semantic_sha256 = _sha256_json(catalog_records)
        catalog_payload, catalog_offsets = _encode_snapshots(catalog_records)
        catalog_part = self._catalog_path.with_suffix(".npz.part")
        with catalog_part.open("wb") as handle:
            np.savez_compressed(
                handle,
                schema_version=np.asarray([SCHEMA_VERSION], dtype=np.int64),
                run_fingerprint=np.asarray(
                    [self.run_fingerprint], dtype=np.str_
                ),
                catalog_schema=np.asarray(
                    [SOLUTION_CATALOG_SCHEMA], dtype=np.str_
                ),
                catalog_row_count=np.asarray(
                    [len(catalog_records)], dtype=np.int64
                ),
                catalog_semantic_sha256=np.asarray(
                    [catalog_semantic_sha256], dtype=np.str_
                ),
                records_utf8=catalog_payload,
                record_offsets=catalog_offsets,
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(catalog_part, self._catalog_path)
        catalog_file_sha256 = _sha256_file(self._catalog_path)

        encoded_snapshots: List[Dict[str, Any]] = []
        for raw_snapshot in snapshots:
            snapshot = {
                key: value
                for key, value in raw_snapshot.items()
                if key not in {TRAIN, VALIDATION}
            }
            snapshot["front_full_state_sha256_semantics"] = (
                CATALOG_STRONG_HASH_SEMANTICS
            )
            snapshot["solution_catalog_semantic_sha256"] = (
                catalog_semantic_sha256
            )
            strong_hashes: Dict[str, str] = {}
            for split in (TRAIN, VALIDATION):
                encoded_points: List[Dict[str, Any]] = []
                hash_points: List[Dict[str, Any]] = []
                for raw_point in raw_snapshot[split]:
                    point = dict(raw_point)
                    member_ids = [
                        str(value)
                        for value in point.pop("member_solution_ids")
                    ]
                    indices = sorted(
                        catalog_indices[solution_id]
                        for solution_id in member_ids
                    )
                    point["member_catalog_indices"] = indices
                    encoded_points.append(point)
                    hash_point = {
                        key: value
                        for key, value in point.items()
                        if key != "member_catalog_indices"
                    }
                    hash_point["member_solution_ids"] = [
                        catalog_solution_ids[index] for index in indices
                    ]
                    hash_points.append(hash_point)
                snapshot[split] = encoded_points
                strong_hashes[split] = (
                    FrontEvolutionRecorder._catalog_bound_front_hash(
                        hash_points,
                        catalog_semantic_sha256=catalog_semantic_sha256,
                    )
                )
            snapshot["front_full_state_sha256"] = strong_hashes
            encoded_snapshots.append(snapshot)

        payload, offsets = _encode_snapshots(encoded_snapshots)
        part_path = self._checkpoints_path.with_suffix(".npz.part")
        with part_path.open("wb") as handle:
            np.savez_compressed(
                handle,
                snapshots_utf8=payload,
                snapshot_offsets=offsets,
                checkpoint_index=np.asarray(
                    [row["checkpoint_index"] for row in rows], dtype=np.int64
                ),
                budget_fraction=np.asarray(
                    [row["budget_fraction"] for row in rows], dtype=np.float64
                ),
                target_evaluations=np.asarray(
                    [row["target_evaluations"] for row in rows], dtype=np.int64
                ),
                source_event_index=np.asarray(
                    [row["source_event_index"] for row in rows], dtype=np.int64
                ),
                source_paired_evaluations=np.asarray(
                    [row["source_paired_evaluations"] for row in rows],
                    dtype=np.int64,
                ),
                carried_forward=np.asarray(
                    [row["carried_forward"] for row in rows], dtype=np.bool_
                ),
                run_fingerprint=np.asarray(
                    [self.run_fingerprint], dtype=np.str_
                ),
                recording_mode=np.asarray([RECORDING_MODE], dtype=np.str_),
                snapshot_encoding=np.asarray(
                    [CATALOG_SNAPSHOT_ENCODING], dtype=np.str_
                ),
                solution_catalog_filename=np.asarray(
                    [self._catalog_path.name], dtype=np.str_
                ),
                solution_catalog_sha256=np.asarray(
                    [catalog_file_sha256], dtype=np.str_
                ),
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(part_path, self._checkpoints_path)

        integrity = {
            "schema_version": SCHEMA_VERSION,
            "recording_mode": RECORDING_MODE,
            "run_id": self.config.run_id,
            "method_id": self.config.method_id,
            "backend_method_id": self.config.backend_method_id,
            "dataset_id": self.config.dataset_id,
            "trial_id": int(self.config.trial_id),
            "run_fingerprint": self.run_fingerprint,
            "initialization_evaluations": int(
                self._initialization_evaluations
            ),
            "number_of_evaluations": int(self._number_of_evaluations),
            "evaluation_budget": int(
                self.config.evaluation_budget
            ),
            "unused_evaluation_budget": int(
                self.config.evaluation_budget
                - self._number_of_evaluations
            ),
            "paired_evaluations": int(self.paired_evaluations),
            "unique_subset_bitvectors": int(self.unique_subset_bitvectors),
            "duplicate_evaluations": int(self.duplicate_evaluations),
            "checkpoint_count": int(len(snapshots)),
            "final_train_coordinate_count": int(len(self._active_groups)),
            "front_checkpoints_sha256": _sha256_file(
                self._checkpoints_path
            ),
            "front_solution_catalog_sha256": catalog_file_sha256,
            "front_solution_catalog_rows": int(len(catalog_records)),
            "recorder_code_sha256": self.recorder_code_sha256,
        }
        integrity_part = self._integrity_path.with_suffix(".json.part")
        with integrity_part.open("w", encoding="utf-8") as handle:
            handle.write(_canonical_json(integrity) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(integrity_part, self._integrity_path)
        self._finalized = True
        return self._artifact_paths()

    def _artifact_paths(self) -> Dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "recording_mode": RECORDING_MODE,
            "run_dir": str(self.config.run_dir),
            "front_checkpoints": str(self._checkpoints_path),
            "front_solution_catalog": str(self._catalog_path),
            "integrity": str(self._integrity_path),
        }


__all__ = ["CheckpointFrontRecorder", "RECORDING_MODE", "SCHEMA_VERSION"]
