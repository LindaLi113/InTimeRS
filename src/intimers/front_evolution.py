"""Exact, replayable Pareto-front evolution artifacts.

The recorder in this module is deliberately an observer.  It receives the
same train/validation coverage pairs that a search method has already
generated, maintains a reporting archive that is never returned to the
search, and writes enough information to reconstruct the front after every
paired subset evaluation.

Two details are important for rule-set search:

* objective coordinates are represented by reduced rational numbers derived
  from TP/FP counts, rather than by floating-point strings;
* every train-objective tie keeps all rule-set members, because tied train
  coordinates can have different validation coordinates.

No public API in this module accepts test data.  Test evaluation remains a
separate, final-only operation.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pyroaring import BitMap

from .experiment_contracts import RunIdentity, SearchLedgerSnapshot


SCHEMA_VERSION = 2
SOLUTION_CATALOG_FILENAME = "front_solution_catalog.npz"
SOLUTION_CATALOG_SCHEMA = "front-solution-record-catalog-v1"
CATALOG_SNAPSHOT_ENCODING = "member-catalog-indices-v1"
CATALOG_STRONG_HASH_SEMANTICS = "catalog-bound-member-ids-v1"
TRAIN = "train"
VALIDATION = "validation"
SPLITS = (TRAIN, VALIDATION)
PHASES = ("initialization", "child")


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_scalar(value: Any, *, field_name: str) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field_name} must be finite")
        return float(value)
    raise TypeError(
        f"{field_name} must be a JSON scalar (str, int, float, bool, or None)"
    )


def _forbidden_test_payload_path(value: Any, *, path: str = "root") -> Optional[str]:
    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            key = str(raw_key)
            lowered = key.lower()
            if lowered == "test" or lowered.startswith("test_") or "_test_" in lowered:
                return f"{path}.{key}"
            found = _forbidden_test_payload_path(child, path=f"{path}.{key}")
            if found is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            found = _forbidden_test_payload_path(child, path=f"{path}[{index}]")
            if found is not None:
                return found
    return None


def _index_set(values: Any, *, split: str, split_size: int) -> set[int]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{split} coverage must be an iterable of row indices")
    result: set[int] = set()
    for raw in values:
        if isinstance(raw, np.generic):
            raw = raw.item()
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise TypeError(f"{split} coverage must contain integer indices")
        index = int(raw)
        if index < 0 or index >= split_size:
            raise ValueError(
                f"{split} coverage index {index} is outside [0, {split_size})"
            )
        result.add(index)
    return result


def _positive_set(values: Any, *, split: str, split_size: int) -> set[int]:
    return _index_set(values, split=f"{split} positive", split_size=split_size)


def _coverage_indices(
    values: Any, *, split: str, split_size: int
) -> Any:
    """Validate coverage while retaining PyRoaring's compressed bitmap.

    Expanding a bitmap with thousands of covered rows into a Python ``set`` on
    every subset evaluation dominates formal-scale recorder time and memory.
    PyRoaring bitmaps are already unique integer collections; an empty-safe
    maximum check is sufficient because the type cannot contain negatives.
    Generic iterables retain the original strict element-by-element validation.
    """

    if isinstance(values, BitMap):
        if len(values) and int(values.max()) >= split_size:
            raise ValueError(
                f"{split} coverage index {int(values.max())} is outside "
                f"[0, {split_size})"
            )
        return values
    return _index_set(values, split=split, split_size=split_size)


def effective_rule_pool_sha256(rule_ids: Sequence[Any]) -> str:
    """Hash the ordered, effective rule IDs used by a decision vector."""

    if isinstance(rule_ids, (str, bytes)) or not isinstance(rule_ids, Sequence):
        raise TypeError("rule_ids must be a sequence")
    json_ids = [
        _json_scalar(value, field_name=f"rule_ids[{index}]")
        for index, value in enumerate(rule_ids)
    ]
    if len({_canonical_json(value) for value in json_ids}) != len(json_ids):
        raise ValueError("rule_ids must be unique")
    return _sha256_json(
        {
            "schema": "effective-rule-pool-v1",
            "ordered_rule_ids": json_ids,
        }
    )


@dataclass(frozen=True, order=True)
class ExactCoordinate:
    """A precision/recall point represented by reduced rational numbers."""

    precision_numerator: int
    precision_denominator: int
    recall_numerator: int
    recall_denominator: int

    @classmethod
    def from_counts(
        cls, *, true_positive: int, false_positive: int, positive_count: int
    ) -> "ExactCoordinate":
        if min(true_positive, false_positive, positive_count) < 0:
            raise ValueError("objective counts must be non-negative")
        if true_positive > positive_count:
            raise ValueError("true_positive cannot exceed positive_count")
        covered = true_positive + false_positive
        precision = Fraction(true_positive, covered) if covered else Fraction(0, 1)
        recall = (
            Fraction(true_positive, positive_count)
            if positive_count
            else Fraction(0, 1)
        )
        return cls(
            int(precision.numerator),
            int(precision.denominator),
            int(recall.numerator),
            int(recall.denominator),
        )

    @property
    def precision(self) -> Fraction:
        return Fraction(self.precision_numerator, self.precision_denominator)

    @property
    def recall(self) -> Fraction:
        return Fraction(self.recall_numerator, self.recall_denominator)

    def dominates(self, other: "ExactCoordinate", *, strict: bool = True) -> bool:
        weak = self.precision >= other.precision and self.recall >= other.recall
        if not weak:
            return False
        if not strict:
            return True
        return self.precision > other.precision or self.recall > other.recall

    def coordinate_id(
        self,
        *,
        dataset_id: str,
        trial_id: int,
        split: str,
        split_sha256: str,
    ) -> str:
        return _sha256_json(
            {
                "schema": "pareto-coordinate-v1",
                "dataset_id": dataset_id,
                "trial_id": int(trial_id),
                "split": split,
                "split_sha256": split_sha256,
                "precision": [
                    self.precision_numerator,
                    self.precision_denominator,
                ],
                "recall": [self.recall_numerator, self.recall_denominator],
            }
        )

    def objective_payload(self) -> Dict[str, Any]:
        return {
            "precision": float(self.precision),
            "recall": float(self.recall),
            "precision_numerator": self.precision_numerator,
            "precision_denominator": self.precision_denominator,
            "recall_numerator": self.recall_numerator,
            "recall_denominator": self.recall_denominator,
        }


def _coordinate_from_payload(payload: Mapping[str, Any]) -> ExactCoordinate:
    return ExactCoordinate(
        int(payload["precision_numerator"]),
        int(payload["precision_denominator"]),
        int(payload["recall_numerator"]),
        int(payload["recall_denominator"]),
    )


def _objective_record(coverage: Any, positives: Any, split_size: int) -> Dict[str, Any]:
    if isinstance(coverage, BitMap) and isinstance(positives, BitMap):
        true_positive = int(coverage.intersection_cardinality(positives))
    else:
        true_positive = len(coverage.intersection(positives))
    false_positive = len(coverage) - true_positive
    coordinate = ExactCoordinate.from_counts(
        true_positive=true_positive,
        false_positive=false_positive,
        positive_count=len(positives),
    )
    return {
        **coordinate.objective_payload(),
        "true_positive_count": int(true_positive),
        "false_positive_count": int(false_positive),
        "positive_count": int(len(positives)),
        "negative_count": int(split_size - len(positives)),
        "covered_count": int(len(coverage)),
    }


def _nondominated_coordinates(
    coordinates: Iterable[ExactCoordinate],
) -> Tuple[ExactCoordinate, ...]:
    """Return the exact 2-D maximisation front in canonical legacy order.

    The previous implementation compared every pair of unique coordinates.
    In two dimensions a decreasing-precision sweep only has to retain the
    greatest recall seen at a *strictly* greater precision.  Coordinates with
    the same numerical precision are processed as one group so that equal
    objective values (including differently encoded, non-reduced rationals)
    remain ties rather than accidentally dominating one another.

    ``unique`` deliberately keeps the dataclass' historical ordering.  The
    sweep is used only to decide membership; the returned tuple therefore has
    exactly the same order as the quadratic reference implementation.
    """

    unique = tuple(sorted(set(coordinates)))
    if len(unique) < 2:
        return unique

    numeric = {
        point: (point.precision, point.recall)
        for point in unique
    }
    ordered = sorted(
        unique,
        key=lambda point: numeric[point],
        reverse=True,
    )
    nondominated: set[ExactCoordinate] = set()
    best_recall_at_greater_precision: Optional[Fraction] = None
    position = 0
    while position < len(ordered):
        precision = numeric[ordered[position]][0]
        end = position + 1
        while end < len(ordered) and numeric[ordered[end]][0] == precision:
            end += 1

        # Within one precision group only the greatest recall can survive.
        group_best_recall = numeric[ordered[position]][1]
        if (
            best_recall_at_greater_precision is None
            or group_best_recall > best_recall_at_greater_precision
        ):
            for point in ordered[position:end]:
                if numeric[point][1] == group_best_recall:
                    nondominated.add(point)
        if (
            best_recall_at_greater_precision is None
            or group_best_recall > best_recall_at_greater_precision
        ):
            best_recall_at_greater_precision = group_best_recall
        position = end

    return tuple(point for point in unique if point in nondominated)


def _exact_hypervolume(points: Iterable[ExactCoordinate]) -> Fraction:
    nondominated = _nondominated_coordinates(points)
    if not nondominated:
        return Fraction(0, 1)
    # For a maximisation front with reference (0, 0), sorting by precision
    # gives non-increasing recall on a nondominated set.
    ordered = sorted(nondominated, key=lambda point: (point.precision, point.recall))
    previous_precision = Fraction(0, 1)
    area = Fraction(0, 1)
    for point in ordered:
        area += (point.precision - previous_precision) * point.recall
        previous_precision = point.precision
    return area


def _snapshot_payload(front: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    return [dict(front[key]) for key in sorted(front)]


_MEMBER_LIST_FIELDS = frozenset(("member_solution_ids", "member_records"))
_REPRESENTATIVE_FIELDS = (
    "representative_solution_id",
    "representative_true_positive_count",
    "representative_false_positive_count",
    "rule_count_of_representative",
)


def _member_record_token(record: Mapping[str, Any]) -> int:
    """Return a domain-separated token for an immutable archive member.

    V2 uses the XOR of these tokens as an incrementally maintainable set
    fingerprint.  It is deliberately only the per-event integrity layer: full
    keyframes retain every member record and carry a SHA-256 over their complete
    canonical JSON representation.
    """

    payload = b"front-member-record-v2\0" + _canonical_json(record).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest(), byteorder="big")


def _member_set_fingerprint(records: Iterable[Mapping[str, Any]]) -> str:
    accumulator = 0
    for record in records:
        accumulator ^= _member_record_token(record)
    return f"{accumulator:064x}"


def _compact_point_state(point: Mapping[str, Any]) -> Dict[str, Any]:
    """Drop the expanding member lists from an event-state hash payload."""

    if "member_set_fingerprint" not in point:
        raise ValueError("v2 front point has no member_set_fingerprint")
    return {
        key: value
        for key, value in point.items()
        if key not in _MEMBER_LIST_FIELDS
    }


def _front_state_sha256(front: Mapping[str, Mapping[str, Any]]) -> str:
    """Hash compact V2 point states without reserialising all tied members."""

    points = [front[key] for key in sorted(front)]
    if points and all("member_set_fingerprint" in point for point in points):
        return _sha256_json([_compact_point_state(point) for point in points])
    # Schema-v1 compatibility for finalized traces produced before compact
    # membership deltas were introduced.
    return _sha256_json([dict(point) for point in points])


def _full_front_state_sha256(front: Mapping[str, Mapping[str, Any]]) -> str:
    """Strong hash used at keyframes, where complete state is written once."""

    return _sha256_json(_snapshot_payload(front))


def _archive_state_sha256(member_count: int, member_set_fingerprint: str) -> str:
    """Hash the compact active-archive membership state."""

    return _sha256_json(
        {
            "schema": "active-archive-membership-v2",
            "member_count": int(member_count),
            "member_set_fingerprint": str(member_set_fingerprint),
        }
    )


@dataclass(frozen=True)
class FrontRecorderConfig:
    run_dir: Path
    run_id: str
    method_id: str
    dataset_id: str
    trial_id: int
    train_size: int
    validation_size: int
    effective_rule_pool_sha256: str
    run_spec_sha256: str
    rule_artifact_sha256: str = ""
    train_split_sha256: str = ""
    validation_split_sha256: str = ""
    backend_method_id: str = ""
    run_identity: Optional[RunIdentity] = None
    evaluation_budget: Optional[int] = None
    keyframe_interval: int = 100
    checkpoint_fractions: Tuple[float, ...] = field(
        default_factory=lambda: tuple(index / 20 for index in range(21))
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_dir", Path(self.run_dir))
        if not self.run_id or not self.method_id or not self.dataset_id:
            raise ValueError("run_id, method_id, and dataset_id must be non-empty")
        if not self.backend_method_id:
            object.__setattr__(self, "backend_method_id", self.method_id)
        if len(self.run_spec_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.run_spec_sha256
        ):
            raise ValueError("run_spec_sha256 must be a lowercase SHA-256 hex digest")
        if self.trial_id <= 0:
            raise ValueError("trial_id must be positive")
        if self.train_size < 0 or self.validation_size < 0:
            raise ValueError("split sizes must be non-negative")
        if self.keyframe_interval <= 0:
            raise ValueError("keyframe_interval must be positive")
        if (
            self.evaluation_budget is not None
            and self.evaluation_budget <= 0
        ):
            raise ValueError("evaluation_budget must be positive when set")
        fractions = tuple(float(value) for value in self.checkpoint_fractions)
        if not fractions:
            raise ValueError("checkpoint_fractions must not be empty")
        if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in fractions):
            raise ValueError("checkpoint fractions must be finite and lie in [0, 1]")
        if tuple(sorted(fractions)) != fractions:
            raise ValueError("checkpoint fractions must be non-decreasing")
        object.__setattr__(self, "checkpoint_fractions", fractions)
        if self.run_identity is not None:
            if not isinstance(self.run_identity, RunIdentity):
                raise TypeError("run_identity must be a RunIdentity")
            identity = self.run_identity
            if identity.run_spec_sha256 != self.run_spec_sha256:
                raise ValueError("run_identity and recorder run_spec_sha256 differ")
            if identity.canonical_run_id != self.run_id:
                raise ValueError("run_identity and recorder run_id differ")
            if identity.paper_method_id != self.method_id:
                raise ValueError("run_identity and recorder paper method differ")
            if identity.backend_method_id != self.backend_method_id:
                raise ValueError("run_identity and recorder backend method differ")
            if identity.dataset_id != self.dataset_id:
                raise ValueError("run_identity and recorder dataset differ")
            if identity.trial_id != self.trial_id:
                raise ValueError("run_identity and recorder trial differ")


class FrontEvolutionRecorder:
    """Maintain and persist an observer-only reporting Pareto archive."""

    def __init__(
        self,
        config: FrontRecorderConfig,
        *,
        train_positive_indices: Any,
        validation_positive_indices: Any,
        rule_ids: Sequence[Any],
        resume: bool = False,
        resume_replay_from_start: bool = False,
        fsync_each_event: bool = True,
    ) -> None:
        self.config = config
        self.rule_ids = tuple(
            _json_scalar(value, field_name=f"rule_ids[{index}]")
            for index, value in enumerate(rule_ids)
        )
        if not self.rule_ids:
            raise ValueError("rule_ids must not be empty")
        computed_pool_hash = effective_rule_pool_sha256(self.rule_ids)
        if config.effective_rule_pool_sha256 != computed_pool_hash:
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
        self._positive_sets = {
            TRAIN: self.train_positives,
            VALIDATION: self.validation_positives,
        }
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
        self.recorder_code_sha256 = _sha256_file(Path(__file__).resolve())
        self.run_fingerprint = _sha256_json(
            {
                "schema": "front-recorder-run-v2",
                "run_id": config.run_id,
                "method_id": config.method_id,
                "backend_method_id": config.backend_method_id,
                "dataset_id": config.dataset_id,
                "trial_id": config.trial_id,
                "train_size": config.train_size,
                "validation_size": config.validation_size,
                "train_positive_indices": sorted(self.train_positives),
                "validation_positive_indices": sorted(self.validation_positives),
                "effective_rule_pool_sha256": config.effective_rule_pool_sha256,
                "rule_artifact_sha256": config.rule_artifact_sha256,
                "run_spec_sha256": config.run_spec_sha256,
                "train_split_sha256": config.train_split_sha256,
                "validation_split_sha256": config.validation_split_sha256,
                "evaluation_budget": config.evaluation_budget,
                "keyframe_interval": config.keyframe_interval,
                "checkpoint_fractions": list(config.checkpoint_fractions),
                "recorder_code_sha256": self.recorder_code_sha256,
                "run_identity": (
                    None
                    if config.run_identity is None
                    else config.run_identity.as_dict()
                ),
            }
        )

        self._solution_records: Dict[str, Dict[str, Any]] = {}
        self._solution_record_tokens: Dict[str, int] = {}
        self._train_groups: Dict[ExactCoordinate, set[str]] = {}
        self._validation_groups: Dict[ExactCoordinate, set[str]] = {}
        # Per-coordinate dictionaries make member additions/removals and the
        # compact XOR fingerprint incremental.  Validation retains groups that
        # are currently dominated because they may re-enter the projected
        # front when a train-archive member is removed later.
        self._group_member_states: Dict[
            str, Dict[ExactCoordinate, _ReplayMemberState]
        ] = {TRAIN: {}, VALIDATION: {}}
        self._current_fronts: Dict[str, Dict[str, Dict[str, Any]]] = {
            TRAIN: {},
            VALIDATION: {},
        }
        self._events: List[Dict[str, Any]] = []
        self._initialization_evaluations = 0
        self._number_of_evaluations = 0
        self._finalized = False
        self._fsync_each_event = bool(fsync_each_event)
        self._observer_recording_time_s = 0.0
        self._resume_replay_from_start = bool(resume_replay_from_start)
        self._resume_replay_cursor = 0
        self._wal_handle: Optional[Any] = None

        self.config.run_dir.mkdir(parents=True, exist_ok=True)
        self._wal_path = self.config.run_dir / "front_events.jsonl.part"
        self._events_gzip_path = self.config.run_dir / "front_events.jsonl.gz"
        self._keyframes_path = self.config.run_dir / "front_keyframes.npz"
        self._checkpoints_path = self.config.run_dir / "front_checkpoints.npz"
        self._catalog_path = self.config.run_dir / SOLUTION_CATALOG_FILENAME
        self._integrity_path = self.config.run_dir / "integrity.json"

        finalized_paths = (
            self._events_gzip_path,
            self._keyframes_path,
            self._checkpoints_path,
            self._catalog_path,
        )
        if self._integrity_path.exists():
            raise RuntimeError("front evolution artifacts are already finalized")
        partial_finalization = [path for path in finalized_paths if path.exists()]
        if partial_finalization:
            if not resume or not self._wal_path.exists():
                raise RuntimeError(
                    "incomplete finalized artifacts exist without an authorized "
                    "WAL recovery"
                )
            # ``integrity.json`` is the commit marker.  If it is absent while
            # the WAL remains, finalize crashed between atomic replacements;
            # the derived files can be rebuilt deterministically from the WAL.
            for path in partial_finalization:
                path.unlink()
        if self._wal_path.exists():
            if not resume:
                raise RuntimeError(
                    "an unfinished front_events.jsonl.part exists; pass resume=True"
                )
            self._resume_from_wal()
            if not self._resume_replay_from_start:
                self._resume_replay_cursor = len(self._events)
        else:
            if self._resume_replay_from_start:
                raise ValueError(
                    "resume_replay_from_start requires an unfinished WAL"
                )
            self._wal_path.touch()
        self._wal_handle = self._wal_path.open("ab", buffering=0)

    def _close_wal_handle(self) -> None:
        handle = self._wal_handle
        if handle is not None:
            handle.close()
            self._wal_handle = None

    def __del__(self) -> None:
        # Best-effort descriptor cleanup for abandoned development runs.  The
        # durability contract remains in explicit write/fsync/finalize paths.
        try:
            self._close_wal_handle()
        except Exception:
            pass

    @property
    def events(self) -> Tuple[Mapping[str, Any], ...]:
        if self._finalized and not self._events and self._events_gzip_path.is_file():
            return tuple(read_front_events(self._events_gzip_path))
        return tuple(self._events)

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
        return int(len(self._solution_records))

    @property
    def duplicate_evaluations(self) -> int:
        return int(self.paired_evaluations - self.unique_subset_bitvectors)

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

    @property
    def observer_recording_time_s(self) -> float:
        return float(self._observer_recording_time_s)

    def _solution_id(self, bits: np.ndarray) -> str:
        packed = np.packbits(bits.astype(np.uint8), bitorder="little").tobytes()
        digest = hashlib.sha256()
        digest.update(b"ruleset-v1\0")
        digest.update(self.config.effective_rule_pool_sha256.encode("ascii"))
        digest.update(b"\0")
        digest.update(str(len(bits)).encode("ascii"))
        digest.update(b"\0")
        digest.update(packed)
        return digest.hexdigest()

    def _normalise_solution(self, solution: Any) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        array = np.asarray(solution, dtype=float).reshape(-1)
        n_rules = len(self.rule_ids)
        if len(array) not in (n_rules, n_rules + 2):
            raise ValueError(
                "solution must contain n_rules decisions, optionally followed by "
                "stored train precision/recall"
            )
        if not np.all(np.isfinite(array)):
            raise ValueError("solution must contain only finite values")
        decisions = array[:n_rules]
        if not np.all((decisions == 0.0) | (decisions == 1.0)):
            raise ValueError("rule-selection decisions must be binary")
        stored_train = array[n_rules:] if len(array) == n_rules + 2 else None
        return decisions.astype(np.uint8), stored_train

    def _make_solution_record(
        self,
        solution: Any,
        train_coverage: Any,
        validation_coverage: Any,
    ) -> Dict[str, Any]:
        bits, stored_train = self._normalise_solution(solution)
        train_indices = _coverage_indices(
            train_coverage, split=TRAIN, split_size=self.config.train_size
        )
        validation_indices = _coverage_indices(
            validation_coverage,
            split=VALIDATION,
            split_size=self.config.validation_size,
        )
        objectives = {
            TRAIN: _objective_record(
                train_indices,
                (
                    self._positive_bitmaps[TRAIN]
                    if isinstance(train_indices, BitMap)
                    else self.train_positives
                ),
                self.config.train_size,
            ),
            VALIDATION: _objective_record(
                validation_indices,
                (
                    self._positive_bitmaps[VALIDATION]
                    if isinstance(validation_indices, BitMap)
                    else self.validation_positives
                ),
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
        solution_id = self._solution_id(bits)
        return {
            "solution_id": solution_id,
            "packed_rule_vector_hex": np.packbits(
                bits, bitorder="little"
            ).tobytes().hex(),
            "selected_rule_indices": selected_indices,
            "selected_rule_ids": [self.rule_ids[index] for index in selected_indices],
            "rule_count": int(len(selected_indices)),
            "objectives": objectives,
        }

    @staticmethod
    def _record_coordinate(record: Mapping[str, Any], split: str) -> ExactCoordinate:
        return _coordinate_from_payload(record["objectives"][split])

    def _point_payload(
        self,
        *,
        split: str,
        coordinate: ExactCoordinate,
        member_solution_ids: Iterable[str],
    ) -> Dict[str, Any]:
        member_ids = tuple(sorted(set(member_solution_ids)))
        if not member_ids:
            raise ValueError("front coordinates must have at least one member")
        representative = min(
            member_ids,
            key=lambda sid: (
                int(self._solution_records[sid]["rule_count"]),
                sid,
            ),
        )
        representative_record = self._solution_records[representative]
        representative_objective = representative_record["objectives"][split]
        coordinate_id = coordinate.coordinate_id(
            dataset_id=self.config.dataset_id,
            trial_id=self.config.trial_id,
            split=split,
            split_sha256=self._split_hashes[split],
        )
        return {
            "coordinate_id": coordinate_id,
            **coordinate.objective_payload(),
            "representative_solution_id": representative,
            "representative_true_positive_count": int(
                representative_objective["true_positive_count"]
            ),
            "representative_false_positive_count": int(
                representative_objective["false_positive_count"]
            ),
            "positive_count": int(representative_objective["positive_count"]),
            "negative_count": int(representative_objective["negative_count"]),
            "rule_count_of_representative": int(
                representative_record["rule_count"]
            ),
            "multiplicity": int(len(member_ids)),
            "member_solution_ids": list(member_ids),
            # Member records are required for exact resume: train-objective
            # ties may project to different validation coordinates.
            "member_records": [self._solution_records[sid] for sid in member_ids],
            "member_set_fingerprint": f"{self._member_fingerprint(member_ids):064x}",
        }

    def _member_fingerprint(self, member_ids: Iterable[str]) -> int:
        """Compute a compact set fingerprint using cached per-record tokens."""

        accumulator = 0
        for solution_id in member_ids:
            token = self._solution_record_tokens.get(solution_id)
            if token is None:
                token = _member_record_token(self._solution_records[solution_id])
                self._solution_record_tokens[solution_id] = token
            accumulator ^= token
        return accumulator

    def _coordinate_id(self, split: str, coordinate: ExactCoordinate) -> str:
        return coordinate.coordinate_id(
            dataset_id=self.config.dataset_id,
            trial_id=self.config.trial_id,
            split=split,
            split_sha256=self._split_hashes[split],
        )

    def _record_token(self, solution_id: str) -> int:
        token = self._solution_record_tokens.get(solution_id)
        if token is None:
            token = _member_record_token(self._solution_records[solution_id])
            self._solution_record_tokens[solution_id] = token
        return token

    def _representative_id(self, member_ids: Iterable[str]) -> str:
        return min(
            member_ids,
            key=lambda solution_id: (
                int(self._solution_records[solution_id]["rule_count"]),
                solution_id,
            ),
        )

    def _compact_point_payload(
        self,
        *,
        split: str,
        coordinate: ExactCoordinate,
        member_count: int,
        member_fingerprint: int,
        representative_id: str,
    ) -> Dict[str, Any]:
        representative_record = self._solution_records[representative_id]
        representative_objective = representative_record["objectives"][split]
        return {
            "coordinate_id": self._coordinate_id(split, coordinate),
            **coordinate.objective_payload(),
            "representative_solution_id": representative_id,
            "representative_true_positive_count": int(
                representative_objective["true_positive_count"]
            ),
            "representative_false_positive_count": int(
                representative_objective["false_positive_count"]
            ),
            "positive_count": int(representative_objective["positive_count"]),
            "negative_count": int(representative_objective["negative_count"]),
            "rule_count_of_representative": int(
                representative_record["rule_count"]
            ),
            "multiplicity": int(member_count),
            "member_set_fingerprint": f"{member_fingerprint:064x}",
        }

    def _prospective_group_summary(
        self,
        *,
        split: str,
        coordinate: ExactCoordinate,
        added_ids: Iterable[str],
        removed_ids: Iterable[str],
    ) -> Tuple[int, int, Optional[str]]:
        groups = (
            self._train_groups if split == TRAIN else self._validation_groups
        )
        existing = groups.get(coordinate, set())
        additions = set(added_ids)
        removals = set(removed_ids)
        if additions.intersection(existing) or not removals.issubset(existing):
            raise RuntimeError("invalid incremental front member transition")
        if additions.intersection(removals):
            raise RuntimeError("front member additions and removals must be disjoint")
        count = len(existing) + len(additions) - len(removals)
        if count == 0:
            return 0, 0, None

        state = self._group_member_states[split].get(coordinate)
        fingerprint = 0 if state is None else state.fingerprint
        for solution_id in removals:
            fingerprint ^= self._record_token(solution_id)
        for solution_id in additions:
            fingerprint ^= self._record_token(solution_id)

        representative_id = None if state is None else state.representative_id
        if representative_id in removals:
            representative_id = None
        candidates: Iterable[str]
        if representative_id is None:
            candidates = (
                solution_id
                for solution_id in (*existing, *additions)
                if solution_id not in removals
            )
            representative_id = self._representative_id(candidates)
        elif additions:
            representative_id = self._representative_id(
                (representative_id, *additions)
            )
        return count, fingerprint, representative_id

    def _prospective_member_ids(
        self,
        *,
        split: str,
        coordinate: ExactCoordinate,
        added_ids: Iterable[str],
        removed_ids: Iterable[str],
    ) -> List[str]:
        groups = (
            self._train_groups if split == TRAIN else self._validation_groups
        )
        members = set(groups.get(coordinate, set()))
        members.difference_update(removed_ids)
        members.update(added_ids)
        return sorted(members)

    def _materialize_compact_point(
        self,
        point: Mapping[str, Any],
        *,
        split: str,
        coordinate: ExactCoordinate,
        added_ids: Iterable[str] = (),
        removed_ids: Iterable[str] = (),
    ) -> Dict[str, Any]:
        member_ids = self._prospective_member_ids(
            split=split,
            coordinate=coordinate,
            added_ids=added_ids,
            removed_ids=removed_ids,
        )
        if len(member_ids) != int(point["multiplicity"]):
            raise RuntimeError("materialized member count differs from compact state")
        return {
            **dict(point),
            "member_solution_ids": member_ids,
            "member_records": [
                self._solution_records[solution_id] for solution_id in member_ids
            ],
        }

    def _materialized_fronts(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        materialized: Dict[str, Dict[str, Dict[str, Any]]] = {
            TRAIN: {},
            VALIDATION: {},
        }
        for split in SPLITS:
            for coordinate_id, point in self._current_fronts[split].items():
                coordinate = _coordinate_from_payload(point)
                materialized[split][coordinate_id] = self._materialize_compact_point(
                    point,
                    split=split,
                    coordinate=coordinate,
                )
        return materialized

    def _plan_train_group_transition(
        self, solution_id: str
    ) -> Tuple[
        Dict[ExactCoordinate, set[str]],
        Dict[ExactCoordinate, set[str]],
    ]:
        coordinate = self._record_coordinate(
            self._solution_records[solution_id], TRAIN
        )
        if coordinate in self._train_groups:
            return {coordinate: {solution_id}}, {}
        if any(existing.dominates(coordinate) for existing in self._train_groups):
            return {}, {}
        dominated = {
            existing: set(self._train_groups[existing])
            for existing in self._train_groups
            if coordinate.dominates(existing)
        }
        return {coordinate: {solution_id}}, dominated

    def _validation_group_transition(
        self,
        added_active_ids: Iterable[str],
        removed_active_ids: Iterable[str],
    ) -> Tuple[
        Dict[ExactCoordinate, set[str]],
        Dict[ExactCoordinate, set[str]],
    ]:
        additions: Dict[ExactCoordinate, set[str]] = {}
        removals: Dict[ExactCoordinate, set[str]] = {}
        for solution_id in added_active_ids:
            coordinate = self._record_coordinate(
                self._solution_records[solution_id], VALIDATION
            )
            additions.setdefault(coordinate, set()).add(solution_id)
        for solution_id in removed_active_ids:
            coordinate = self._record_coordinate(
                self._solution_records[solution_id], VALIDATION
            )
            removals.setdefault(coordinate, set()).add(solution_id)
        return additions, removals

    def _plan_split_front_transition(
        self,
        *,
        split: str,
        additions: Mapping[ExactCoordinate, set[str]],
        removals: Mapping[ExactCoordinate, set[str]],
    ) -> Tuple[
        Dict[str, Dict[str, Any]],
        Dict[str, Any],
        Dict[ExactCoordinate, Tuple[int, int, Optional[str]]],
    ]:
        groups = (
            self._train_groups if split == TRAIN else self._validation_groups
        )
        touched = set(additions).union(removals)
        summaries: Dict[ExactCoordinate, Tuple[int, int, Optional[str]]] = {}
        next_group_coordinates = set(groups)
        for coordinate in touched:
            summary = self._prospective_group_summary(
                split=split,
                coordinate=coordinate,
                added_ids=additions.get(coordinate, ()),
                removed_ids=removals.get(coordinate, ()),
            )
            summaries[coordinate] = summary
            if summary[0] == 0:
                next_group_coordinates.discard(coordinate)
            else:
                next_group_coordinates.add(coordinate)

        if split == TRAIN:
            visible_coordinates = tuple(sorted(next_group_coordinates))
        else:
            visible_coordinates = _nondominated_coordinates(
                next_group_coordinates
            )

        previous = self._current_fronts[split]
        current: Dict[str, Dict[str, Any]] = {}
        coordinate_by_id: Dict[str, ExactCoordinate] = {}
        for coordinate in visible_coordinates:
            coordinate_id = self._coordinate_id(split, coordinate)
            coordinate_by_id[coordinate_id] = coordinate
            if coordinate not in touched and coordinate_id in previous:
                current[coordinate_id] = previous[coordinate_id]
                continue
            if coordinate in summaries:
                count, fingerprint, representative_id = summaries[coordinate]
            else:
                state = self._group_member_states[split][coordinate]
                count = len(groups[coordinate])
                fingerprint = state.fingerprint
                representative_id = state.representative_id
            if count <= 0 or representative_id is None:
                raise RuntimeError("visible front coordinate has no members")
            current[coordinate_id] = self._compact_point_payload(
                split=split,
                coordinate=coordinate,
                member_count=count,
                member_fingerprint=fingerprint,
                representative_id=representative_id,
            )

        previous_ids = set(previous)
        current_ids = set(current)
        added_coordinate_ids = current_ids - previous_ids
        removed_coordinate_ids = previous_ids - current_ids
        common_ids = previous_ids.intersection(current_ids)
        touched_ids = {
            self._coordinate_id(split, coordinate)
            for coordinate in touched
        }
        updated_ids = common_ids.intersection(touched_ids)

        updated_points: List[Dict[str, Any]] = []
        for coordinate_id in sorted(updated_ids):
            coordinate = coordinate_by_id[coordinate_id]
            added_member_ids = sorted(additions.get(coordinate, ()))
            removed_member_ids = sorted(removals.get(coordinate, ()))
            new_point = current[coordinate_id]
            update: Dict[str, Any] = {
                "coordinate_id": coordinate_id,
                "added_member_solution_ids": added_member_ids,
                "added_member_records": [
                    self._solution_records[solution_id]
                    for solution_id in added_member_ids
                ],
                "removed_member_solution_ids": removed_member_ids,
                "multiplicity_after": int(new_point["multiplicity"]),
                "member_set_fingerprint_after": str(
                    new_point["member_set_fingerprint"]
                ),
            }
            if any(
                previous[coordinate_id].get(field_name)
                != new_point.get(field_name)
                for field_name in _REPRESENTATIVE_FIELDS
            ):
                update["representative_after"] = {
                    field_name: new_point[field_name]
                    for field_name in _REPRESENTATIVE_FIELDS
                }
            updated_points.append(update)

        union = previous_ids.union(current_ids)
        hypervolume = _exact_hypervolume(
            _coordinate_from_payload(point) for point in current.values()
        )
        delta = {
            "previous_front_state_sha256": _front_state_sha256(previous),
            "front_state_sha256": _front_state_sha256(current),
            "added_points": [
                self._materialize_compact_point(
                    current[coordinate_id],
                    split=split,
                    coordinate=coordinate_by_id[coordinate_id],
                    added_ids=additions.get(
                        coordinate_by_id[coordinate_id], ()
                    ),
                    removed_ids=removals.get(
                        coordinate_by_id[coordinate_id], ()
                    ),
                )
                for coordinate_id in sorted(added_coordinate_ids)
            ],
            "removed_coordinate_ids": sorted(removed_coordinate_ids),
            "updated_point_encoding": "member-delta-v1",
            "updated_points": updated_points,
            "front_point_count": int(len(current)),
            "front_ruleset_count": int(
                sum(int(point["multiplicity"]) for point in current.values())
            ),
            "front_hv": float(hypervolume),
            "front_hv_exact_numerator": int(hypervolume.numerator),
            "front_hv_exact_denominator": int(hypervolume.denominator),
            "front_added_count": int(len(added_coordinate_ids)),
            "front_removed_count": int(len(removed_coordinate_ids)),
            "front_updated_count": int(len(updated_ids)),
            "front_coordinate_jaccard_with_previous": float(
                len(previous_ids.intersection(current_ids)) / len(union)
                if union
                else 1.0
            ),
        }
        return current, delta, summaries

    def _commit_group_transition(
        self,
        *,
        split: str,
        additions: Mapping[ExactCoordinate, set[str]],
        removals: Mapping[ExactCoordinate, set[str]],
        summaries: Mapping[
            ExactCoordinate, Tuple[int, int, Optional[str]]
        ],
    ) -> None:
        groups = (
            self._train_groups if split == TRAIN else self._validation_groups
        )
        states = self._group_member_states[split]
        for coordinate in set(additions).union(removals):
            group = groups.setdefault(coordinate, set())
            state = states.get(coordinate)
            if state is None:
                state = _ReplayMemberState({}, 0, "")
            for solution_id in removals.get(coordinate, ()):
                group.remove(solution_id)
                state.records_by_id.pop(solution_id)
            for solution_id in additions.get(coordinate, ()):
                group.add(solution_id)
                state.records_by_id[solution_id] = self._solution_records[solution_id]
            count, fingerprint, representative_id = summaries[coordinate]
            if count == 0:
                if group or state.records_by_id:
                    raise RuntimeError("empty group transition retained members")
                groups.pop(coordinate, None)
                states.pop(coordinate, None)
            else:
                if len(group) != count or set(state.records_by_id) != group:
                    raise RuntimeError("committed group state differs from plan")
                if representative_id is None:
                    raise RuntimeError("non-empty group has no representative")
                state.fingerprint = fingerprint
                state.representative_id = representative_id
                states[coordinate] = state

    def _build_fronts(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        return self._materialized_fronts()

    @staticmethod
    def _front_delta(
        previous: Mapping[str, Mapping[str, Any]],
        current: Mapping[str, Mapping[str, Any]],
    ) -> Dict[str, Any]:
        previous_ids = set(previous)
        current_ids = set(current)
        added_ids = current_ids - previous_ids
        removed_ids = previous_ids - current_ids
        common_ids = previous_ids.intersection(current_ids)
        updated_ids = {
            coordinate_id
            for coordinate_id in common_ids
            if (
                previous[coordinate_id].get("member_solution_ids")
                != current[coordinate_id].get("member_solution_ids")
                or previous[coordinate_id].get("member_set_fingerprint")
                != current[coordinate_id].get("member_set_fingerprint")
                or any(
                    previous[coordinate_id].get(field_name)
                    != current[coordinate_id].get(field_name)
                    for field_name in _REPRESENTATIVE_FIELDS
                )
            )
        }
        if added_ids.intersection(updated_ids) or removed_ids.intersection(updated_ids):
            raise RuntimeError("front delta sets must be disjoint")
        union = previous_ids.union(current_ids)
        jaccard = (
            len(previous_ids.intersection(current_ids)) / len(union)
            if union
            else 1.0
        )
        points = [_coordinate_from_payload(point) for point in current.values()]
        hypervolume = _exact_hypervolume(points)
        updated_points: List[Dict[str, Any]] = []
        dynamic_fields = set(_MEMBER_LIST_FIELDS).union(
            _REPRESENTATIVE_FIELDS,
            {"multiplicity", "member_set_fingerprint"},
        )
        for coordinate_id in sorted(updated_ids):
            old_point = previous[coordinate_id]
            new_point = current[coordinate_id]
            old_static = {
                key: value for key, value in old_point.items() if key not in dynamic_fields
            }
            new_static = {
                key: value for key, value in new_point.items() if key not in dynamic_fields
            }
            if old_static != new_static:
                raise RuntimeError(
                    "an existing coordinate changed immutable objective fields"
                )

            old_member_ids = {str(value) for value in old_point["member_solution_ids"]}
            new_member_ids = {str(value) for value in new_point["member_solution_ids"]}
            added_member_ids = sorted(new_member_ids - old_member_ids)
            removed_member_ids = sorted(old_member_ids - new_member_ids)
            records_by_id = {
                str(record["solution_id"]): record
                for record in new_point["member_records"]
            }
            update: Dict[str, Any] = {
                "coordinate_id": coordinate_id,
                "added_member_solution_ids": added_member_ids,
                "added_member_records": [
                    records_by_id[solution_id] for solution_id in added_member_ids
                ],
                "removed_member_solution_ids": removed_member_ids,
                "multiplicity_after": int(new_point["multiplicity"]),
                "member_set_fingerprint_after": str(
                    new_point["member_set_fingerprint"]
                ),
            }
            representative_changed = any(
                old_point.get(field_name) != new_point.get(field_name)
                for field_name in _REPRESENTATIVE_FIELDS
            )
            if representative_changed:
                update["representative_after"] = {
                    field_name: new_point[field_name]
                    for field_name in _REPRESENTATIVE_FIELDS
                }
            updated_points.append(update)

        return {
            "previous_front_state_sha256": _front_state_sha256(previous),
            "front_state_sha256": _front_state_sha256(current),
            "added_points": [dict(current[key]) for key in sorted(added_ids)],
            "removed_coordinate_ids": sorted(removed_ids),
            "updated_point_encoding": "member-delta-v1",
            "updated_points": updated_points,
            "front_point_count": int(len(current)),
            "front_ruleset_count": int(
                sum(int(point["multiplicity"]) for point in current.values())
            ),
            "front_hv": float(hypervolume),
            "front_hv_exact_numerator": int(hypervolume.numerator),
            "front_hv_exact_denominator": int(hypervolume.denominator),
            "front_added_count": int(len(added_ids)),
            "front_removed_count": int(len(removed_ids)),
            "front_updated_count": int(len(updated_ids)),
            "front_coordinate_jaccard_with_previous": float(jaccard),
        }

    def _write_wal_event(self, event: Mapping[str, Any]) -> None:
        payload = (_canonical_json(event) + "\n").encode("utf-8")
        handle = self._wal_handle
        if handle is None or handle.closed:
            raise RuntimeError("front-event WAL is not open")
        written = handle.write(payload)
        if written != len(payload):
            raise OSError("short write while appending front event")
        if self._fsync_each_event:
            os.fsync(handle.fileno())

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
        """Record one evaluation and account for observer-only wall time."""

        started = time.perf_counter()
        try:
            return self._record_evaluation_impl(
                solution,
                train_coverage,
                validation_coverage,
                native_event_index=native_event_index,
                native_event_type=native_event_type,
                within_native_event_evaluation_offset=(
                    within_native_event_evaluation_offset
                ),
                phase=phase,
            )
        finally:
            self._observer_recording_time_s += time.perf_counter() - started

    def _record_evaluation_impl(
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
        """Record one paired train/validation subset evaluation atomically."""

        if self._finalized:
            raise RuntimeError("cannot record after finalize")
        if phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}")
        if native_event_index < 0:
            raise ValueError("native_event_index must be non-negative")
        if not native_event_type:
            raise ValueError("native_event_type must be non-empty")
        if within_native_event_evaluation_offset <= 0:
            raise ValueError("within_native_event_evaluation_offset must be positive")

        record = self._make_solution_record(
            solution, train_coverage, validation_coverage
        )
        if self._resume_replay_cursor < len(self._events):
            expected = self._events[self._resume_replay_cursor]
            expected_metadata = (
                int(expected["native_event_index"]),
                str(expected["native_event_type"]),
                int(expected["within_native_event_evaluation_offset"]),
                str(expected["phase"]),
            )
            observed_metadata = (
                int(native_event_index),
                str(native_event_type),
                int(within_native_event_evaluation_offset),
                str(phase),
            )
            if _canonical_json(expected["observed_solution"]) != _canonical_json(record):
                raise ValueError(
                    "replayed proposal diverges from the unfinished front trace"
                )
            if expected_metadata != observed_metadata:
                raise ValueError(
                    "replayed native-event metadata diverges from the unfinished trace"
                )
            self._resume_replay_cursor += 1
            return int(expected["front_event_index"])
        solution_id = str(record["solution_id"])
        previous_record = self._solution_records.get(solution_id)
        duplicate = previous_record is not None
        if duplicate and _canonical_json(previous_record) != _canonical_json(record):
            raise ValueError(
                "the same solution_id was evaluated with conflicting statistics"
            )

        event_index = len(self._events) + 1
        initialization_count = self._initialization_evaluations + int(
            phase == "initialization"
        )
        child_count = self._number_of_evaluations + int(phase == "child")
        if (
            self.config.evaluation_budget is not None
            and child_count > self.config.evaluation_budget
        ):
            raise ValueError("evaluation budget would be exceeded")
        budget_fraction = (
            child_count / self.config.evaluation_budget
            if self.config.evaluation_budget is not None
            else None
        )
        inserted_solution = False
        try:
            if not duplicate:
                self._solution_records[solution_id] = record
                inserted_solution = True
                train_additions, train_removals = (
                    self._plan_train_group_transition(solution_id)
                )
            else:
                train_additions, train_removals = {}, {}

            added_active_ids = {
                member
                for members in train_additions.values()
                for member in members
            }
            removed_active_ids = {
                member
                for members in train_removals.values()
                for member in members
            }
            validation_additions, validation_removals = (
                self._validation_group_transition(
                    added_active_ids, removed_active_ids
                )
            )
            train_front, train_delta, train_summaries = (
                self._plan_split_front_transition(
                    split=TRAIN,
                    additions=train_additions,
                    removals=train_removals,
                )
            )
            validation_front, validation_delta, validation_summaries = (
                self._plan_split_front_transition(
                    split=VALIDATION,
                    additions=validation_additions,
                    removals=validation_removals,
                )
            )
            current_fronts = {
                TRAIN: train_front,
                VALIDATION: validation_front,
            }
            active_member_count = (
                sum(len(members) for members in self._train_groups.values())
                + len(added_active_ids)
                - len(removed_active_ids)
            )
            archive_fingerprint_value = 0
            for point in current_fronts[TRAIN].values():
                archive_fingerprint_value ^= int(
                    str(point["member_set_fingerprint"]), 16
                )
            archive_fingerprint = f"{archive_fingerprint_value:064x}"
            search_ledger = SearchLedgerSnapshot(
                attempted_proposals_cumulative=int(child_count),
                paired_subset_evaluations_cumulative=int(event_index),
                train_objective_calls_cumulative=int(event_index),
                validation_objective_calls_cumulative=int(event_index),
                unique_subset_bitvectors_cumulative=int(
                    len(self._solution_records)
                ),
                cache_hits_cumulative=0,
                duplicate_evaluations_cumulative=int(
                    event_index - len(self._solution_records)
                ),
                initialization_evaluations_cumulative=int(
                    initialization_count
                ),
                number_of_evaluations_cumulative=int(child_count),
            )
            event = {
                "schema_version": SCHEMA_VERSION,
                "run_fingerprint": self.run_fingerprint,
                "run_id": self.config.run_id,
                "method_id": self.config.method_id,
                "paper_method_id": self.config.method_id,
                "backend_method_id": self.config.backend_method_id,
                "dataset_id": self.config.dataset_id,
                "trial_id": int(self.config.trial_id),
                "run_spec_sha256": self.config.run_spec_sha256,
                "run_identity": (
                    None
                    if self.config.run_identity is None
                    else self.config.run_identity.as_dict()
                ),
                "front_event_index": int(event_index),
                "paired_evaluation_index": int(event_index),
                "paired_subset_evaluations_cumulative": int(event_index),
                "initialization_evaluations_cumulative": int(
                    initialization_count
                ),
                "number_of_evaluations_cumulative": int(child_count),
                "budget_fraction": (
                    None if budget_fraction is None else float(budget_fraction)
                ),
                "native_event_index": int(native_event_index),
                "native_event_type": str(native_event_type),
                "within_native_event_evaluation_offset": int(
                    within_native_event_evaluation_offset
                ),
                "phase": phase,
                "evaluation_ledger": search_ledger.as_dict(),
                "base_keyframe_index": int(
                    (event_index // self.config.keyframe_interval)
                    * self.config.keyframe_interval
                ),
                "observed_solution": record,
                "archive_member_transition": {
                    "duplicate_evaluation": bool(duplicate),
                    "added_solution_ids": sorted(added_active_ids),
                    "removed_solution_ids": sorted(removed_active_ids),
                    "active_archive_member_count": int(active_member_count),
                    "archive_member_set_fingerprint": archive_fingerprint,
                    "archive_state_sha256": _archive_state_sha256(
                        active_member_count, archive_fingerprint
                    ),
                },
                # A paired evaluation is one transaction.  Keeping both split
                # deltas in one JSONL record prevents half-written train-only
                # events during recovery.
                "splits": {
                    TRAIN: {
                        "front_semantics": "train_nondominated_reporting_archive",
                        **train_delta,
                    },
                    VALIDATION: {
                        "front_semantics": (
                            "validation_nondominated_projection_of_active_train_archive"
                        ),
                        **validation_delta,
                    },
                },
            }
            self._write_wal_event(event)
        except Exception:
            if inserted_solution:
                self._solution_records.pop(solution_id, None)
                self._solution_record_tokens.pop(solution_id, None)
            raise

        # The WAL append is the transaction boundary.  All prospective group
        # states were validated above, so these in-memory commits do not need
        # expensive full-archive rollback copies.
        self._commit_group_transition(
            split=TRAIN,
            additions=train_additions,
            removals=train_removals,
            summaries=train_summaries,
        )
        self._commit_group_transition(
            split=VALIDATION,
            additions=validation_additions,
            removals=validation_removals,
            summaries=validation_summaries,
        )
        self._events.append(event)
        self._resume_replay_cursor = len(self._events)
        self._current_fronts = current_fronts
        self._initialization_evaluations = initialization_count
        self._number_of_evaluations = child_count
        return event_index

    def record_batch(
        self,
        solutions: Any,
        coverages: Sequence[Any],
        *,
        native_event_index: int,
        native_event_type: str,
        phase: str,
    ) -> Tuple[int, ...]:
        """Record a batch in its supplied, objective-independent order."""

        solution_matrix = np.asarray(solutions, dtype=float)
        if solution_matrix.ndim != 2:
            raise ValueError("solutions must be a two-dimensional matrix")
        if isinstance(coverages, (str, bytes)) or not isinstance(coverages, Sequence):
            raise TypeError("coverages must be a sequence")
        if len(solution_matrix) != len(coverages):
            raise ValueError("solutions and coverages must align")
        indices: List[int] = []
        for offset, (solution, coverage_pair) in enumerate(
            zip(solution_matrix, coverages), start=1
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
        return tuple(indices)

    def current_snapshot(self) -> Dict[str, Any]:
        fronts = self._materialized_fronts()
        return {
            "evaluation_index": int(self.paired_evaluations),
            TRAIN: _snapshot_payload(fronts[TRAIN]),
            VALIDATION: _snapshot_payload(fronts[VALIDATION]),
        }

    def _resume_from_wal(self) -> None:
        raw = self._wal_path.read_bytes()
        last_newline = raw.rfind(b"\n")
        complete = b"" if last_newline < 0 else raw[: last_newline + 1]
        if complete != raw:
            # A single paired event occupies one line, so dropping an
            # incomplete tail is a transaction rollback rather than a partial
            # split rollback.
            with self._wal_path.open("wb") as handle:
                handle.write(complete)
                handle.flush()
                os.fsync(handle.fileno())
        solution_records: Dict[str, Dict[str, Any]] = {}
        events = [
            _intern_event_solution_records(json.loads(line), solution_records)
            for line in complete.decode("utf-8").splitlines()
            if line.strip()
        ]
        if any(
            int(event.get("schema_version", 1)) != SCHEMA_VERSION
            for event in events
        ):
            raise ValueError(
                "unfinished front trace schema version does not match the recorder"
            )
        if any(event.get("run_fingerprint") != self.run_fingerprint for event in events):
            raise ValueError("unfinished front trace provenance does not match config")
        replayed = replay_front_events(events)
        self._events = [dict(event) for event in events]
        self._solution_records = solution_records
        replayed_fronts = replayed["front_maps"]
        self._current_fronts = {
            split: {
                coordinate_id: _compact_point_state(point)
                for coordinate_id, point in replayed_fronts[split].items()
            }
            for split in SPLITS
        }
        self._train_groups = {}
        self._validation_groups = {}
        for point in replayed_fronts[TRAIN].values():
            coordinate = _coordinate_from_payload(point)
            self._train_groups[coordinate] = set(point["member_solution_ids"])
        active_solution_ids = {
            solution_id
            for members in self._train_groups.values()
            for solution_id in members
        }
        for solution_id in active_solution_ids:
            coordinate = self._record_coordinate(
                self._solution_records[solution_id], VALIDATION
            )
            self._validation_groups.setdefault(coordinate, set()).add(solution_id)
        self._group_member_states = {TRAIN: {}, VALIDATION: {}}
        for split, groups in (
            (TRAIN, self._train_groups),
            (VALIDATION, self._validation_groups),
        ):
            for coordinate, members in groups.items():
                records_by_id = {
                    solution_id: self._solution_records[solution_id]
                    for solution_id in members
                }
                self._group_member_states[split][coordinate] = _ReplayMemberState(
                    records_by_id=records_by_id,
                    fingerprint=self._member_fingerprint(members),
                    representative_id=self._representative_id(members),
                )
        if events:
            last = events[-1]
            self._initialization_evaluations = int(
                last["initialization_evaluations_cumulative"]
            )
            self._number_of_evaluations = int(last["number_of_evaluations_cumulative"])

    def _checkpoint_rows(self) -> List[Dict[str, Any]]:
        budget = (
            self.config.evaluation_budget
            if self.config.evaluation_budget is not None
            else self._number_of_evaluations
        )
        if budget is None:
            budget = 0
        rows: List[Dict[str, Any]] = []
        total = self.paired_evaluations
        previous_source: Optional[int] = None
        for checkpoint_index, fraction_value in enumerate(
            self.config.checkpoint_fractions
        ):
            fraction = Fraction(str(fraction_value))
            child_target = (fraction.numerator * budget) // fraction.denominator
            target = self._initialization_evaluations + child_target
            source = min(target, total)
            rows.append(
                {
                    "checkpoint_index": checkpoint_index,
                    "budget_fraction": float(fraction_value),
                    "target_evaluations": int(target),
                    "source_event_index": int(source),
                    "source_paired_evaluations": int(source),
                    # A row is carried whenever it has no new real evaluation
                    # relative to the previous checkpoint.  ``source < target``
                    # covers early termination; equality with the previous
                    # source also covers duplicate floor(q * B) targets for a
                    # small development budget.
                    "carried_forward": bool(
                        checkpoint_index > 0
                        and (source < target or source == previous_source)
                    ),
                }
            )
            previous_source = int(source)
        return rows

    @staticmethod
    def _catalog_bound_front_hash(
        points_with_member_ids: Sequence[Mapping[str, Any]],
        *,
        catalog_semantic_sha256: str,
    ) -> str:
        return _sha256_json(
            {
                "schema": CATALOG_STRONG_HASH_SEMANTICS,
                "solution_catalog_semantic_sha256": (
                    catalog_semantic_sha256
                ),
                "points": [dict(point) for point in points_with_member_ids],
            }
        )

    @classmethod
    def _catalog_snapshot_from_replay_maps(
        cls,
        evaluation_index: int,
        maps: Mapping[str, Mapping[str, Mapping[str, Any]]],
        member_caches: Mapping[str, Mapping[str, _ReplayMemberState]],
        *,
        catalog_index_by_solution_id: Mapping[str, int],
        catalog_solution_ids: Sequence[str],
        catalog_semantic_sha256: str,
    ) -> Dict[str, Any]:
        snapshot: Dict[str, Any] = {
            "evaluation_index": int(evaluation_index),
            "front_full_state_sha256_semantics": (
                CATALOG_STRONG_HASH_SEMANTICS
            ),
            "solution_catalog_semantic_sha256": catalog_semantic_sha256,
        }
        hashes: Dict[str, str] = {}
        for split in SPLITS:
            compact_points: List[Dict[str, Any]] = []
            hash_points: List[Dict[str, Any]] = []
            for coordinate_id in sorted(maps[split]):
                point = maps[split][coordinate_id]
                state = member_caches[split].get(coordinate_id)
                if state is None:
                    # This path is used only for an empty-from-start replay,
                    # but retaining the fallback makes the helper robust to a
                    # fully materialized base point.
                    member_ids = [
                        str(value)
                        for value in point.get("member_solution_ids", ())
                    ]
                else:
                    member_ids = sorted(state.records_by_id)
                try:
                    indices = sorted(
                        int(catalog_index_by_solution_id[solution_id])
                        for solution_id in member_ids
                    )
                except KeyError as error:
                    raise RuntimeError(
                        "snapshot member is absent from the solution catalog"
                    ) from error
                ordered_member_ids = [
                    str(catalog_solution_ids[index]) for index in indices
                ]
                if ordered_member_ids != sorted(member_ids):
                    raise RuntimeError(
                        "catalog order does not preserve member identity order"
                    )
                compact_point = {
                    key: value
                    for key, value in point.items()
                    if key not in _MEMBER_LIST_FIELDS
                }
                compact_point["member_catalog_indices"] = indices
                compact_points.append(compact_point)
                hash_point = {
                    key: value
                    for key, value in compact_point.items()
                    if key != "member_catalog_indices"
                }
                hash_point["member_solution_ids"] = ordered_member_ids
                hash_points.append(hash_point)
            snapshot[split] = compact_points
            hashes[split] = cls._catalog_bound_front_hash(
                hash_points,
                catalog_semantic_sha256=catalog_semantic_sha256,
            )
        snapshot["front_full_state_sha256"] = hashes
        return snapshot

    def _snapshots_at(
        self,
        indices: Iterable[int],
        *,
        catalog_index_by_solution_id: Optional[Mapping[str, int]] = None,
        catalog_solution_ids: Optional[Sequence[str]] = None,
        catalog_semantic_sha256: Optional[str] = None,
    ) -> Dict[int, Dict[str, Any]]:
        targets = sorted(set(int(index) for index in indices))
        if any(index < 0 or index > self.paired_evaluations for index in targets):
            raise ValueError("snapshot index outside recorded event range")
        snapshots: Dict[int, Dict[str, Any]] = {}
        maps: Dict[str, Dict[str, Dict[str, Any]]] = {TRAIN: {}, VALIDATION: {}}
        member_caches: Dict[str, Dict[str, _ReplayMemberState]] = {
            TRAIN: {},
            VALIDATION: {},
        }
        if 0 in targets:
            if catalog_index_by_solution_id is None:
                snapshots[0] = _snapshot_with_strong_hashes(0, maps)
            else:
                if catalog_solution_ids is None or catalog_semantic_sha256 is None:
                    raise RuntimeError("catalog snapshot metadata is incomplete")
                snapshots[0] = self._catalog_snapshot_from_replay_maps(
                    0,
                    maps,
                    member_caches,
                    catalog_index_by_solution_id=catalog_index_by_solution_id,
                    catalog_solution_ids=catalog_solution_ids,
                    catalog_semantic_sha256=catalog_semantic_sha256,
                )
        target_set = set(targets)
        for event in self._events:
            index = int(event["front_event_index"])
            _apply_event_to_front_maps(event, maps, member_caches)
            if index in target_set:
                if catalog_index_by_solution_id is None:
                    _materialize_replay_front_maps(maps, member_caches)
                    snapshots[index] = _snapshot_with_strong_hashes(index, maps)
                else:
                    if (
                        catalog_solution_ids is None
                        or catalog_semantic_sha256 is None
                    ):
                        raise RuntimeError("catalog snapshot metadata is incomplete")
                    snapshots[index] = self._catalog_snapshot_from_replay_maps(
                        index,
                        maps,
                        member_caches,
                        catalog_index_by_solution_id=(
                            catalog_index_by_solution_id
                        ),
                        catalog_solution_ids=catalog_solution_ids,
                        catalog_semantic_sha256=catalog_semantic_sha256,
                    )
        if set(snapshots) != set(targets):
            raise RuntimeError("failed to construct all requested snapshots")
        return snapshots

    @staticmethod
    def _write_npz_atomic(path: Path, **arrays: Any) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)

    @staticmethod
    def _encode_json_payloads(
        payloads: Sequence[Mapping[str, Any]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Encode variable-length JSON without object or padded string arrays."""

        chunks = [_canonical_json(payload).encode("utf-8") for payload in payloads]
        offsets = [0]
        for chunk in chunks:
            offsets.append(offsets[-1] + len(chunk))
        combined = b"".join(chunks)
        return (
            np.frombuffer(combined, dtype=np.uint8).copy(),
            np.asarray(offsets, dtype=np.int64),
        )

    def finalize(self) -> Dict[str, Any]:
        """Validate, atomically write final artifacts, and close the trace."""

        if self._finalized:
            raise RuntimeError("front evolution recorder is already finalized")
        if self._resume_replay_cursor < len(self._events):
            raise RuntimeError(
                "cannot finalize before the restarted search has replayed the "
                "entire unfinished event prefix"
            )
        replayed = replay_front_events(self._events)
        materialized_fronts = self._materialized_fronts()
        if replayed["front_maps"] != materialized_fronts:
            raise RuntimeError("front event replay differs from recorder state")

        checkpoints = self._checkpoint_rows()
        checkpoint_sources = [row["source_event_index"] for row in checkpoints]
        keyframe_reasons: Dict[int, int] = {0: 1}
        for index in range(
            self.config.keyframe_interval,
            self.paired_evaluations + 1,
            self.config.keyframe_interval,
        ):
            keyframe_reasons[index] = keyframe_reasons.get(index, 0) | 2
        for index in checkpoint_sources:
            keyframe_reasons[index] = keyframe_reasons.get(index, 0) | 4
        keyframe_reasons[self.paired_evaluations] = (
            keyframe_reasons.get(self.paired_evaluations, 0) | 8
        )
        keyframe_reasons[self._initialization_evaluations] = (
            keyframe_reasons.get(self._initialization_evaluations, 0) | 16
        )
        snapshot_indices = set(keyframe_reasons).union(checkpoint_sources)
        catalog_solution_ids = sorted(self._solution_records)
        catalog_records = [
            self._solution_records[solution_id]
            for solution_id in catalog_solution_ids
        ]
        catalog_index_by_solution_id = {
            solution_id: index
            for index, solution_id in enumerate(catalog_solution_ids)
        }
        catalog_semantic_sha256 = _sha256_json(catalog_records)
        catalog_payload, catalog_offsets = self._encode_json_payloads(
            catalog_records
        )
        self._write_npz_atomic(
            self._catalog_path,
            schema_version=np.asarray([SCHEMA_VERSION], dtype=np.int64),
            run_fingerprint=np.asarray([self.run_fingerprint], dtype=np.str_),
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
        catalog_file_sha256 = _sha256_file(self._catalog_path)
        snapshots = self._snapshots_at(
            snapshot_indices,
            catalog_index_by_solution_id=catalog_index_by_solution_id,
            catalog_solution_ids=catalog_solution_ids,
            catalog_semantic_sha256=catalog_semantic_sha256,
        )

        # One JSONL line is one complete paired-evaluation transaction.
        gzip_temporary = self._events_gzip_path.with_suffix(".jsonl.gz.tmp")
        with gzip_temporary.open("wb") as raw_handle:
            with gzip.GzipFile(
                fileobj=raw_handle, mode="wb", filename="", mtime=0
            ) as gzip_handle:
                for event in self._events:
                    gzip_handle.write((_canonical_json(event) + "\n").encode("utf-8"))
            raw_handle.flush()
            os.fsync(raw_handle.fileno())
        os.replace(gzip_temporary, self._events_gzip_path)

        keyframe_indices = sorted(keyframe_reasons)
        keyframe_payload, keyframe_offsets = self._encode_json_payloads(
            [snapshots[index] for index in keyframe_indices]
        )
        self._write_npz_atomic(
            self._keyframes_path,
            schema_version=np.asarray([SCHEMA_VERSION], dtype=np.int64),
            run_fingerprint=np.asarray([self.run_fingerprint], dtype=np.str_),
            snapshot_encoding=np.asarray(
                [CATALOG_SNAPSHOT_ENCODING], dtype=np.str_
            ),
            solution_catalog_filename=np.asarray(
                [self._catalog_path.name], dtype=np.str_
            ),
            solution_catalog_sha256=np.asarray(
                [catalog_file_sha256], dtype=np.str_
            ),
            keyframe_event_index=np.asarray(keyframe_indices, dtype=np.int64),
            keyframe_reason_mask=np.asarray(
                [keyframe_reasons[index] for index in keyframe_indices],
                dtype=np.int64,
            ),
            snapshots_utf8=keyframe_payload,
            snapshot_offsets=keyframe_offsets,
        )

        checkpoint_payload, checkpoint_offsets = self._encode_json_payloads(
            [snapshots[row["source_event_index"]] for row in checkpoints]
        )
        self._write_npz_atomic(
            self._checkpoints_path,
            schema_version=np.asarray([SCHEMA_VERSION], dtype=np.int64),
            run_fingerprint=np.asarray([self.run_fingerprint], dtype=np.str_),
            snapshot_encoding=np.asarray(
                [CATALOG_SNAPSHOT_ENCODING], dtype=np.str_
            ),
            solution_catalog_filename=np.asarray(
                [self._catalog_path.name], dtype=np.str_
            ),
            solution_catalog_sha256=np.asarray(
                [catalog_file_sha256], dtype=np.str_
            ),
            checkpoint_index=np.asarray(
                [row["checkpoint_index"] for row in checkpoints], dtype=np.int64
            ),
            budget_fraction=np.asarray(
                [row["budget_fraction"] for row in checkpoints], dtype=np.float64
            ),
            target_evaluations=np.asarray(
                [row["target_evaluations"] for row in checkpoints], dtype=np.int64
            ),
            source_event_index=np.asarray(
                [row["source_event_index"] for row in checkpoints], dtype=np.int64
            ),
            source_paired_evaluations=np.asarray(
                [row["source_paired_evaluations"] for row in checkpoints],
                dtype=np.int64,
            ),
            carried_forward=np.asarray(
                [row["carried_forward"] for row in checkpoints], dtype=np.bool_
            ),
            snapshots_utf8=checkpoint_payload,
            snapshot_offsets=checkpoint_offsets,
        )

        integrity = {
            "schema_version": SCHEMA_VERSION,
            "run_fingerprint": self.run_fingerprint,
            "run_id": self.config.run_id,
            "method_id": self.config.method_id,
            "paper_method_id": self.config.method_id,
            "backend_method_id": self.config.backend_method_id,
            "dataset_id": self.config.dataset_id,
            "trial_id": int(self.config.trial_id),
            "run_identity": (
                None
                if self.config.run_identity is None
                else self.config.run_identity.as_dict()
            ),
            "effective_rule_pool_sha256": (
                self.config.effective_rule_pool_sha256
            ),
            "rule_artifact_sha256": self.config.rule_artifact_sha256,
            "train_split_sha256": self.config.train_split_sha256,
            "validation_split_sha256": self.config.validation_split_sha256,
            "evaluation_budget": self.config.evaluation_budget,
            "checkpoint_fractions": list(self.config.checkpoint_fractions),
            "run_spec_sha256": self.config.run_spec_sha256,
            "recorder_code_sha256": self.recorder_code_sha256,
            "front_event_count": int(len(self._events)),
            "initialization_evaluations": int(self._initialization_evaluations),
            "number_of_evaluations": int(self._number_of_evaluations),
            "paired_evaluations": int(self.paired_evaluations),
            "unique_subset_bitvectors": int(self.unique_subset_bitvectors),
            "duplicate_evaluations": int(self.duplicate_evaluations),
            "evaluation_ledger": self.search_ledger_snapshot().as_dict(),
            "keyframe_count": int(len(keyframe_indices)),
            "checkpoint_count": int(len(checkpoints)),
            "solution_catalog": {
                "schema": SOLUTION_CATALOG_SCHEMA,
                "filename": self._catalog_path.name,
                "row_count": int(len(catalog_records)),
                "semantic_sha256": catalog_semantic_sha256,
                "file_sha256": catalog_file_sha256,
            },
            "final_front_full_state_sha256": {
                split: _full_front_state_sha256(materialized_fronts[split])
                for split in SPLITS
            },
            "test_split_present": False,
            "replay_validated": True,
            "files": {
                self._events_gzip_path.name: _sha256_file(self._events_gzip_path),
                self._keyframes_path.name: _sha256_file(self._keyframes_path),
                self._checkpoints_path.name: _sha256_file(self._checkpoints_path),
                self._catalog_path.name: catalog_file_sha256,
            },
        }
        temporary_integrity = self._integrity_path.with_suffix(".json.tmp")
        with temporary_integrity.open("w", encoding="utf-8") as handle:
            handle.write(_canonical_json(integrity) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_integrity, self._integrity_path)
        self._close_wal_handle()
        self._wal_path.unlink(missing_ok=True)
        self._finalized = True
        result = {
            "schema_version": SCHEMA_VERSION,
            "run_fingerprint": self.run_fingerprint,
            "run_dir": str(self.config.run_dir.resolve()),
            "front_events": str(self._events_gzip_path.resolve()),
            "front_keyframes": str(self._keyframes_path.resolve()),
            "front_checkpoints": str(self._checkpoints_path.resolve()),
            "front_solution_catalog": str(self._catalog_path.resolve()),
            "integrity": str(self._integrity_path.resolve()),
            "front_event_count": int(len(self._events)),
            "keyframe_count": int(len(keyframe_indices)),
            "checkpoint_count": int(len(checkpoints)),
        }
        # Downstream trace finalization re-reads the canonical gzip artifact.
        # Releasing the in-memory event trees first prevents a 50k run from
        # holding two complete copies simultaneously.  ``events`` remains a
        # semantically identical lazy view for callers that explicitly ask.
        self._events.clear()
        return result


def _representative_payload(
    records_by_id: Mapping[str, Mapping[str, Any]], *, split: str
) -> Dict[str, Any]:
    if not records_by_id:
        raise ValueError("a front coordinate must retain at least one member")
    representative_id = min(
        records_by_id,
        key=lambda solution_id: (
            int(records_by_id[solution_id]["rule_count"]),
            solution_id,
        ),
    )
    record = records_by_id[representative_id]
    objective = record["objectives"][split]
    return {
        "representative_solution_id": representative_id,
        "representative_true_positive_count": int(objective["true_positive_count"]),
        "representative_false_positive_count": int(
            objective["false_positive_count"]
        ),
        "rule_count_of_representative": int(record["rule_count"]),
    }


def _validated_full_point(point: Mapping[str, Any], *, split: str) -> Dict[str, Any]:
    """Copy and validate one complete V2 point (event add or keyframe)."""

    copied = dict(point)
    member_ids_raw = copied.get("member_solution_ids")
    records_raw = copied.get("member_records")
    if (
        isinstance(member_ids_raw, (str, bytes))
        or not isinstance(member_ids_raw, Sequence)
        or isinstance(records_raw, (str, bytes))
        or not isinstance(records_raw, Sequence)
    ):
        raise ValueError("a complete front point must contain member IDs and records")
    member_ids = [str(value) for value in member_ids_raw]
    if member_ids != sorted(member_ids) or len(set(member_ids)) != len(member_ids):
        raise ValueError("front member solution IDs must be unique and sorted")
    records: List[Dict[str, Any]] = []
    for raw_record in records_raw:
        if not isinstance(raw_record, Mapping):
            raise ValueError("front member records must be mappings")
        records.append(dict(raw_record))
    record_ids = [str(record.get("solution_id", "")) for record in records]
    if record_ids != member_ids:
        raise ValueError("front member records must align with member solution IDs")
    if int(copied.get("multiplicity", -1)) != len(member_ids):
        raise ValueError("front multiplicity does not match member records")
    expected_fingerprint = _member_set_fingerprint(records)
    if str(copied.get("member_set_fingerprint", "")) != expected_fingerprint:
        raise ValueError("front member-set fingerprint mismatch")
    expected_representative = _representative_payload(
        {solution_id: record for solution_id, record in zip(member_ids, records)},
        split=split,
    )
    if any(
        copied.get(field_name) != value
        for field_name, value in expected_representative.items()
    ):
        raise ValueError("front representative metadata does not match its members")
    copied["member_solution_ids"] = member_ids
    copied["member_records"] = records
    return copied


@dataclass
class _ReplayMemberState:
    """Incremental member state used while replaying V2 deltas.

    ``member_solution_ids`` and ``member_records`` are the only expanding
    fields in a front point.  Re-sorting and rebuilding them after every
    one-member delta makes a long objective tie quadratic.  Replay instead
    validates and updates this dictionary in constant expected time, while
    compact point metadata continues to be checked after every event.  Full,
    canonically sorted lists are materialised only for a requested snapshot or
    the final replay result.
    """

    records_by_id: Dict[str, Dict[str, Any]]
    fingerprint: int
    representative_id: str

    @classmethod
    def from_point(cls, point: Mapping[str, Any]) -> "_ReplayMemberState":
        member_ids = [str(value) for value in point["member_solution_ids"]]
        records = [dict(record) for record in point["member_records"]]
        records_by_id = {
            str(record["solution_id"]): record for record in records
        }
        if set(records_by_id) != set(member_ids) or len(records_by_id) != len(
            member_ids
        ):
            raise ValueError("existing front point member records are inconsistent")
        return cls(
            records_by_id=records_by_id,
            fingerprint=int(str(point["member_set_fingerprint"]), 16),
            representative_id=str(point["representative_solution_id"]),
        )

    def materialize(self, point: Dict[str, Any]) -> None:
        ordered_ids = sorted(self.records_by_id)
        point["member_solution_ids"] = ordered_ids
        point["member_records"] = [
            self.records_by_id[solution_id] for solution_id in ordered_ids
        ]


def _apply_member_update(
    update: Mapping[str, Any],
    point: Dict[str, Any],
    *,
    split: str,
    member_state: Optional[_ReplayMemberState] = None,
) -> _ReplayMemberState:
    added_ids_raw = update.get("added_member_solution_ids", ())
    removed_ids_raw = update.get("removed_member_solution_ids", ())
    added_records_raw = update.get("added_member_records", ())
    if any(
        isinstance(values, (str, bytes)) or not isinstance(values, Sequence)
        for values in (added_ids_raw, removed_ids_raw, added_records_raw)
    ):
        raise ValueError("member delta IDs and records must be sequences")
    added_ids = [str(value) for value in added_ids_raw]
    removed_ids = [str(value) for value in removed_ids_raw]
    if (
        added_ids != sorted(added_ids)
        or removed_ids != sorted(removed_ids)
        or len(set(added_ids)) != len(added_ids)
        or len(set(removed_ids)) != len(removed_ids)
        or set(added_ids).intersection(removed_ids)
    ):
        raise ValueError("member delta IDs must be sorted, unique, and disjoint")
    added_records: List[Dict[str, Any]] = []
    for raw_record in added_records_raw:
        if not isinstance(raw_record, Mapping):
            raise ValueError("added member records must be mappings")
        added_records.append(dict(raw_record))
    if [str(record.get("solution_id", "")) for record in added_records] != added_ids:
        raise ValueError("added member records must align with added member IDs")

    if member_state is None:
        member_state = _ReplayMemberState.from_point(point)
    records_by_id = member_state.records_by_id
    if any(solution_id in records_by_id for solution_id in added_ids):
        raise ValueError("member delta adds an existing solution")
    if any(solution_id not in records_by_id for solution_id in removed_ids):
        raise ValueError("member delta removes a missing solution")

    fingerprint = member_state.fingerprint
    for solution_id in removed_ids:
        fingerprint ^= _member_record_token(records_by_id.pop(solution_id))
    for solution_id, record in zip(added_ids, added_records):
        records_by_id[solution_id] = record
        fingerprint ^= _member_record_token(record)
    fingerprint_after = f"{fingerprint:064x}"
    if fingerprint_after != str(update.get("member_set_fingerprint_after", "")):
        raise ValueError("member delta resulting fingerprint mismatch")

    multiplicity_after = int(update.get("multiplicity_after", -1))
    if multiplicity_after != len(records_by_id):
        raise ValueError("member delta multiplicity mismatch")
    representative_id = member_state.representative_id
    if representative_id not in records_by_id:
        representative_id = min(
            records_by_id,
            key=lambda solution_id: (
                int(records_by_id[solution_id]["rule_count"]),
                solution_id,
            ),
        )
    else:
        representative_id = min(
            (representative_id, *added_ids),
            key=lambda solution_id: (
                int(records_by_id[solution_id]["rule_count"]),
                solution_id,
            ),
        )
    representative_record = records_by_id[representative_id]
    representative_objective = representative_record["objectives"][split]
    expected_representative = {
        "representative_solution_id": representative_id,
        "representative_true_positive_count": int(
            representative_objective["true_positive_count"]
        ),
        "representative_false_positive_count": int(
            representative_objective["false_positive_count"]
        ),
        "rule_count_of_representative": int(representative_record["rule_count"]),
    }
    representative_changed = any(
        point.get(field_name) != value
        for field_name, value in expected_representative.items()
    )
    representative_after = update.get("representative_after")
    if representative_changed:
        if not isinstance(representative_after, Mapping) or dict(
            representative_after
        ) != expected_representative:
            raise ValueError("member delta omits or corrupts representative change")
    elif representative_after is not None and dict(representative_after) != (
        expected_representative
    ):
        raise ValueError("member delta has a spurious representative change")

    point["multiplicity"] = multiplicity_after
    point["member_set_fingerprint"] = fingerprint_after
    point.update(expected_representative)
    member_state.fingerprint = fingerprint
    member_state.representative_id = representative_id
    return member_state


def _apply_split_delta_v1(
    delta: Mapping[str, Any], front: Dict[str, Dict[str, Any]]
) -> None:
    """Replay the original full-point update encoding for old artifacts."""

    if delta.get("previous_front_state_sha256") != _sha256_json(
        _snapshot_payload(front)
    ):
        raise ValueError("front delta previous-state hash mismatch")
    added = {str(point["coordinate_id"]): dict(point) for point in delta["added_points"]}
    updated = {
        str(point["coordinate_id"]): dict(point) for point in delta["updated_points"]
    }
    removed = {str(value) for value in delta["removed_coordinate_ids"]}
    if (
        set(added).intersection(updated)
        or set(added).intersection(removed)
        or set(updated).intersection(removed)
    ):
        raise ValueError("added/removed/updated coordinate sets must be disjoint")
    if any(key in front for key in added):
        raise ValueError("front delta adds an existing coordinate")
    if any(key not in front for key in removed):
        raise ValueError("front delta removes a missing coordinate")
    if any(key not in front for key in updated):
        raise ValueError("front delta updates a missing coordinate")
    for key in removed:
        del front[key]
    front.update(added)
    front.update(updated)
    if _sha256_json(_snapshot_payload(front)) != delta.get("front_state_sha256"):
        raise ValueError("front delta resulting-state hash mismatch")


def _apply_split_delta(
    delta: Mapping[str, Any],
    front: Dict[str, Dict[str, Any]],
    *,
    split: str,
    schema_version: int,
    member_cache: Optional[Dict[str, _ReplayMemberState]] = None,
) -> None:
    if schema_version < 2:
        _apply_split_delta_v1(delta, front)
    else:
        if delta.get("previous_front_state_sha256") != _front_state_sha256(front):
            raise ValueError("front delta previous-state hash mismatch")
        if delta.get("updated_point_encoding") != "member-delta-v1":
            raise ValueError("unknown v2 updated-point encoding")
        added = {
            str(point["coordinate_id"]): _validated_full_point(point, split=split)
            for point in delta["added_points"]
        }
        updates = {
            str(update["coordinate_id"]): update
            for update in delta["updated_points"]
        }
        removed = {str(value) for value in delta["removed_coordinate_ids"]}
        if (
            set(added).intersection(updates)
            or set(added).intersection(removed)
            or set(updates).intersection(removed)
        ):
            raise ValueError("added/removed/updated coordinate sets must be disjoint")
        if any(key in front for key in added):
            raise ValueError("front delta adds an existing coordinate")
        if any(key not in front for key in removed):
            raise ValueError("front delta removes a missing coordinate")
        if any(key not in front for key in updates):
            raise ValueError("front delta updates a missing coordinate")
        for key in removed:
            del front[key]
            if member_cache is not None:
                member_cache.pop(key, None)
        front.update(added)
        if member_cache is not None:
            for key, point in added.items():
                member_cache[key] = _ReplayMemberState.from_point(point)
        for key, update in updates.items():
            state = None if member_cache is None else member_cache.get(key)
            state = _apply_member_update(
                update,
                front[key],
                split=split,
                member_state=state,
            )
            if member_cache is not None:
                member_cache[key] = state
            else:
                # Preserve the private helper's eager legacy behaviour when it
                # is used without the full-replay side cache.
                state.materialize(front[key])
        if _front_state_sha256(front) != delta.get("front_state_sha256"):
            raise ValueError("front delta resulting-state hash mismatch")

    if len(front) != int(delta["front_point_count"]):
        raise ValueError("front point count mismatch after replay")
    if sum(int(point["multiplicity"]) for point in front.values()) != int(
        delta["front_ruleset_count"]
    ):
        raise ValueError("front ruleset count mismatch after replay")
    hv = _exact_hypervolume(_coordinate_from_payload(point) for point in front.values())
    if hv.numerator != int(delta["front_hv_exact_numerator"]) or hv.denominator != int(
        delta["front_hv_exact_denominator"]
    ):
        raise ValueError("front exact hypervolume mismatch after replay")


def _apply_event_to_front_maps(
    event: Mapping[str, Any],
    maps: Dict[str, Dict[str, Dict[str, Any]]],
    member_caches: Optional[Dict[str, Dict[str, _ReplayMemberState]]] = None,
) -> None:
    if set(event.get("splits", {})) != set(SPLITS):
        raise ValueError("a paired event must contain exactly train and validation")
    schema_version = int(event.get("schema_version", 1))
    for split in SPLITS:
        _apply_split_delta(
            event["splits"][split],
            maps[split],
            split=split,
            schema_version=schema_version,
            member_cache=(
                None if member_caches is None else member_caches[split]
            ),
        )
    if schema_version >= 2:
        archive_fingerprint_value = 0
        archive_member_count = 0
        for point in maps[TRAIN].values():
            archive_fingerprint_value ^= int(
                str(point["member_set_fingerprint"]), 16
            )
            archive_member_count += int(point["multiplicity"])
        archive_fingerprint = f"{archive_fingerprint_value:064x}"
        transition = event.get("archive_member_transition", {})
        if int(transition.get("active_archive_member_count", -1)) != (
            archive_member_count
        ):
            raise ValueError("active archive member count mismatch after replay")
        if str(transition.get("archive_member_set_fingerprint", "")) != (
            archive_fingerprint
        ):
            raise ValueError("active archive membership fingerprint mismatch")
        if str(transition.get("archive_state_sha256", "")) != (
            _archive_state_sha256(archive_member_count, archive_fingerprint)
        ):
            raise ValueError("active archive compact state hash mismatch")


def _materialize_replay_front_maps(
    maps: Dict[str, Dict[str, Dict[str, Any]]],
    member_caches: Mapping[str, Mapping[str, _ReplayMemberState]],
) -> None:
    """Synchronise lazy replay member lists before exposing a full snapshot."""

    for split in SPLITS:
        cache = member_caches[split]
        for coordinate_id, point in maps[split].items():
            state = cache.get(coordinate_id)
            if state is not None:
                state.materialize(point)


def _snapshot_with_strong_hashes(
    evaluation_index: int,
    maps: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> Dict[str, Any]:
    snapshot = {
        "evaluation_index": int(evaluation_index),
        TRAIN: _snapshot_payload(maps[TRAIN]),
        VALIDATION: _snapshot_payload(maps[VALIDATION]),
    }
    snapshot["front_full_state_sha256"] = {
        split: _sha256_json(snapshot[split]) for split in SPLITS
    }
    return snapshot


def _maps_from_snapshot(
    snapshot: Mapping[str, Any],
) -> Tuple[int, Dict[str, Dict[str, Dict[str, Any]]]]:
    evaluation_index = int(snapshot.get("evaluation_index", -1))
    if evaluation_index < 0:
        raise ValueError("base snapshot evaluation_index must be non-negative")
    maps: Dict[str, Dict[str, Dict[str, Any]]] = {TRAIN: {}, VALIDATION: {}}
    strong_hashes = snapshot.get("front_full_state_sha256")
    strong_hash_semantics = snapshot.get(
        "front_full_state_sha256_semantics"
    )
    catalog_semantic_sha256 = snapshot.get(
        "solution_catalog_semantic_sha256"
    )
    for split in SPLITS:
        raw_points = snapshot.get(split)
        if (
            isinstance(raw_points, (str, bytes))
            or not isinstance(raw_points, Sequence)
        ):
            raise ValueError("base snapshot must contain both front sequences")
        if isinstance(strong_hashes, Mapping):
            if strong_hash_semantics is None:
                observed_strong_hash = _sha256_json(list(raw_points))
            elif strong_hash_semantics == CATALOG_STRONG_HASH_SEMANTICS:
                if not isinstance(catalog_semantic_sha256, str) or len(
                    catalog_semantic_sha256
                ) != 64:
                    raise ValueError(
                        "base catalog snapshot has invalid semantic SHA-256"
                    )
                hash_points = []
                for raw_point in raw_points:
                    if not isinstance(raw_point, Mapping):
                        raise ValueError(
                            "base snapshot front points must be mappings"
                        )
                    hash_points.append(
                        {
                            key: value
                            for key, value in raw_point.items()
                            if key != "member_records"
                        }
                    )
                observed_strong_hash = (
                    FrontEvolutionRecorder._catalog_bound_front_hash(
                        hash_points,
                        catalog_semantic_sha256=catalog_semantic_sha256,
                    )
                )
            else:
                raise ValueError("unknown base snapshot strong-hash semantics")
            if observed_strong_hash != str(strong_hashes.get(split, "")):
                raise ValueError("base snapshot full-state SHA-256 mismatch")
        for raw_point in raw_points:
            if not isinstance(raw_point, Mapping):
                raise ValueError("base snapshot front points must be mappings")
            if "member_set_fingerprint" in raw_point:
                point = _validated_full_point(raw_point, split=split)
            else:
                point = dict(raw_point)
            coordinate_id = str(point.get("coordinate_id", ""))
            if not coordinate_id or coordinate_id in maps[split]:
                raise ValueError("base snapshot coordinate IDs must be non-empty and unique")
            maps[split][coordinate_id] = point
    return evaluation_index, maps


def replay_front_events(
    events: Sequence[Mapping[str, Any]],
    *,
    through_evaluation: Optional[int] = None,
    base_snapshot: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Replay transactional deltas, optionally from one complete keyframe."""

    if base_snapshot is None:
        base_index = 0
        maps: Dict[str, Dict[str, Dict[str, Any]]] = {
            TRAIN: {},
            VALIDATION: {},
        }
    else:
        base_index, maps = _maps_from_snapshot(base_snapshot)
    member_caches: Dict[str, Dict[str, _ReplayMemberState]] = {
        TRAIN: {},
        VALIDATION: {},
    }
    if through_evaluation is not None and through_evaluation < base_index:
        raise ValueError("through_evaluation precedes the supplied base snapshot")

    selected_events = [
        event
        for event in events
        if int(event["front_event_index"]) > base_index
        and (
            through_evaluation is None
            or int(event["front_event_index"]) <= through_evaluation
        )
    ]
    expected_index = base_index + 1
    if selected_events:
        first = selected_events[0]
        first_phase = str(first["phase"])
        previous_initialization = int(
            first["initialization_evaluations_cumulative"]
        ) - int(first_phase == "initialization")
        previous_child = int(first["number_of_evaluations_cumulative"]) - int(
            first_phase == "child"
        )
        first_native_index = int(first["native_event_index"])
        first_native_offset = int(first["within_native_event_evaluation_offset"])
        if first_native_offset > 1:
            previous_native_index = first_native_index
            previous_native_type: Optional[str] = str(first["native_event_type"])
            previous_native_offset = first_native_offset - 1
        else:
            previous_native_index = first_native_index - 1
            previous_native_type = None
            previous_native_offset = 0
    else:
        previous_initialization = 0
        previous_child = 0
        previous_native_index = -1
        previous_native_type = None
        previous_native_offset = 0
    previous_ledger: Optional[SearchLedgerSnapshot] = None
    event_identity: Optional[Tuple[Any, ...]] = None
    previous_budget_fraction = -1.0
    for event in selected_events:
        index = int(event["front_event_index"])
        if index != expected_index:
            raise ValueError("front event indices must be consecutive after the base")
        if int(event["paired_evaluation_index"]) != index:
            raise ValueError("paired_evaluation_index must equal front_event_index")
        if int(event["paired_subset_evaluations_cumulative"]) != index:
            raise ValueError(
                "paired_subset_evaluations_cumulative must equal front_event_index"
            )
        initialization = int(event["initialization_evaluations_cumulative"])
        child = int(event["number_of_evaluations_cumulative"])
        if initialization + child != index:
            raise ValueError("initialization + child counts must equal event index")
        phase = event["phase"]
        if phase == "initialization":
            if initialization != previous_initialization + 1 or child != previous_child:
                raise ValueError("invalid initialization counter transition")
        elif phase == "child":
            if child != previous_child + 1 or initialization != previous_initialization:
                raise ValueError("invalid child counter transition")
        else:
            raise ValueError("unknown front event phase")
        ledger = SearchLedgerSnapshot.from_mapping(event.get("evaluation_ledger"))
        if (
            ledger.paired_subset_evaluations_cumulative != index
            or ledger.initialization_evaluations_cumulative != initialization
            or ledger.number_of_evaluations_cumulative != child
        ):
            raise ValueError("front event evaluation ledger disagrees with event counters")
        ledger.assert_monotone_after(previous_ledger)
        previous_ledger = ledger
        current_identity = (
            event.get("run_id"),
            event.get("run_spec_sha256"),
            event.get("paper_method_id"),
            event.get("backend_method_id"),
            event.get("dataset_id"),
            event.get("trial_id"),
            _canonical_json(event.get("run_identity")),
        )
        if event_identity is None:
            event_identity = current_identity
        elif event_identity != current_identity:
            raise ValueError("front event identity changed within one run")
        native_index = int(event["native_event_index"])
        native_type = str(event["native_event_type"])
        native_offset = int(event["within_native_event_evaluation_offset"])
        if native_index < 0 or native_index < previous_native_index:
            raise ValueError("native event indices must be non-decreasing")
        if native_offset <= 0:
            raise ValueError("native event offsets must be positive")
        if native_index == previous_native_index:
            if native_type != previous_native_type:
                raise ValueError("one native event index cannot change event type")
            if native_offset != previous_native_offset + 1:
                raise ValueError("native event offsets must be consecutive")
        elif native_offset != 1:
            raise ValueError("a new native event must start at offset one")
        raw_budget_fraction = event.get("budget_fraction")
        if raw_budget_fraction is not None:
            budget_fraction = float(raw_budget_fraction)
            if (
                not math.isfinite(budget_fraction)
                or budget_fraction < 0.0
                or budget_fraction > 1.0
                or budget_fraction < previous_budget_fraction
            ):
                raise ValueError(
                    "budget fractions must be finite, bounded, and non-decreasing"
                )
            previous_budget_fraction = budget_fraction
        _apply_event_to_front_maps(event, maps, member_caches)
        previous_initialization = initialization
        previous_child = child
        previous_native_index = native_index
        previous_native_type = native_type
        previous_native_offset = native_offset
        expected_index += 1
    _materialize_replay_front_maps(maps, member_caches)
    return {
        "evaluation_index": expected_index - 1,
        "front_maps": maps,
        TRAIN: _snapshot_payload(maps[TRAIN]),
        VALIDATION: _snapshot_payload(maps[VALIDATION]),
    }


def read_front_events(path: Path) -> List[Dict[str, Any]]:
    """Read finalized gzip events; corruption fails closed."""

    path = Path(path)
    solution_records: Dict[str, Dict[str, Any]] = {}
    events: List[Dict[str, Any]] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                event = json.loads(line)
                events.append(
                    _intern_event_solution_records(event, solution_records)
                )
    replay_front_events(events)
    return events


def _intern_event_solution_records(
    event: Mapping[str, Any],
    solution_records: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Share immutable record objects while retaining the exact event schema.

    V2 JSON necessarily repeats a just-observed record in its member delta.
    Interning after line-wise parsing avoids holding two or more independent
    Python object trees per solution during formal-scale replay; canonical JSON
    bytes and the dictionaries returned to callers remain unchanged.
    """

    copied = dict(event)

    def intern(raw_record: Mapping[str, Any]) -> Dict[str, Any]:
        if not isinstance(raw_record, Mapping):
            raise ValueError("front event solution record must be a mapping")
        record = dict(raw_record)
        solution_id = str(record.get("solution_id", ""))
        if not solution_id:
            raise ValueError("front event solution record has no solution_id")
        previous = solution_records.get(solution_id)
        if previous is None:
            solution_records[solution_id] = record
            return record
        if previous != record:
            raise ValueError("conflicting immutable solution records in front trace")
        return previous

    copied["observed_solution"] = intern(copied["observed_solution"])
    raw_splits = copied.get("splits")
    if not isinstance(raw_splits, Mapping):
        raise ValueError("front event has no split deltas")
    split_payloads: Dict[str, Dict[str, Any]] = {}
    for split, raw_delta in raw_splits.items():
        if not isinstance(raw_delta, Mapping):
            raise ValueError("front split delta must be a mapping")
        delta = dict(raw_delta)
        added_points: List[Dict[str, Any]] = []
        for raw_point in delta.get("added_points", ()):
            if not isinstance(raw_point, Mapping):
                raise ValueError("front added point must be a mapping")
            point = dict(raw_point)
            point["member_records"] = [
                intern(record) for record in point.get("member_records", ())
            ]
            added_points.append(point)
        delta["added_points"] = added_points
        updated_points: List[Dict[str, Any]] = []
        for raw_update in delta.get("updated_points", ()):
            if not isinstance(raw_update, Mapping):
                raise ValueError("front updated point must be a mapping")
            update = dict(raw_update)
            if "added_member_records" in update:
                update["added_member_records"] = [
                    intern(record)
                    for record in update.get("added_member_records", ())
                ]
            # Schema-v1 updated points contain full member records rather than
            # the V2 member-delta field.
            if "member_records" in update:
                update["member_records"] = [
                    intern(record) for record in update["member_records"]
                ]
            updated_points.append(update)
        delta["updated_points"] = updated_points
        split_payloads[str(split)] = delta
    copied["splits"] = split_payloads
    return copied


def read_npz_snapshots(path: Path) -> List[Dict[str, Any]]:
    """Decode no-pickle snapshots and hydrate catalog-indexed members.

    Older artifacts embed complete member records in every snapshot and remain
    readable.  New artifacts store immutable records once in a sibling catalog
    and use compact integer membership indices; callers receive the same full
    snapshot dictionaries in both cases.
    """

    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        payload = np.asarray(data["snapshots_utf8"], dtype=np.uint8).tobytes()
        offsets = np.asarray(data["snapshot_offsets"], dtype=np.int64)
        encoding = None
        catalog_filename = None
        catalog_file_sha256 = None
        run_fingerprint = None
        if "snapshot_encoding" in data.files:
            raw_encoding = np.asarray(data["snapshot_encoding"], dtype=np.str_)
            raw_filename = np.asarray(
                data["solution_catalog_filename"], dtype=np.str_
            )
            raw_catalog_sha = np.asarray(
                data["solution_catalog_sha256"], dtype=np.str_
            )
            raw_fingerprint = np.asarray(data["run_fingerprint"], dtype=np.str_)
            if any(
                value.shape != (1,)
                for value in (
                    raw_encoding,
                    raw_filename,
                    raw_catalog_sha,
                    raw_fingerprint,
                )
            ):
                raise ValueError("catalog snapshot pointers must be scalar arrays")
            encoding = str(raw_encoding[0])
            catalog_filename = str(raw_filename[0])
            catalog_file_sha256 = str(raw_catalog_sha[0])
            run_fingerprint = str(raw_fingerprint[0])
    if offsets.ndim != 1 or len(offsets) == 0 or int(offsets[0]) != 0:
        raise ValueError("invalid snapshot offsets")
    if np.any(np.diff(offsets) < 0) or int(offsets[-1]) != len(payload):
        raise ValueError("snapshot offsets do not match UTF-8 payload")
    snapshots = [
        json.loads(payload[int(start) : int(end)].decode("utf-8"))
        for start, end in zip(offsets[:-1], offsets[1:])
    ]

    if encoding is not None:
        if encoding != CATALOG_SNAPSHOT_ENCODING:
            raise ValueError("unknown snapshot membership encoding")
        if (
            catalog_filename is None
            or Path(catalog_filename).name != catalog_filename
            or catalog_filename != SOLUTION_CATALOG_FILENAME
        ):
            raise ValueError("unsafe or unexpected solution catalog filename")
        if catalog_file_sha256 is None or len(catalog_file_sha256) != 64:
            raise ValueError("invalid solution catalog SHA-256 pointer")
        catalog_path = path.parent / catalog_filename
        if not catalog_path.is_file() or _sha256_file(catalog_path) != (
            catalog_file_sha256
        ):
            raise ValueError("solution catalog file SHA-256 mismatch")
        catalog_records = read_solution_record_catalog(
            catalog_path,
            expected_run_fingerprint=run_fingerprint,
        )
        catalog_semantic_sha256 = _sha256_json(catalog_records)
        catalog_solution_ids = [
            str(record["solution_id"]) for record in catalog_records
        ]
        for snapshot in snapshots:
            if snapshot.get("front_full_state_sha256_semantics") != (
                CATALOG_STRONG_HASH_SEMANTICS
            ):
                raise ValueError("catalog snapshot strong-hash semantics mismatch")
            if snapshot.get("solution_catalog_semantic_sha256") != (
                catalog_semantic_sha256
            ):
                raise ValueError("catalog snapshot semantic SHA-256 mismatch")
            strong_hashes = snapshot.get("front_full_state_sha256")
            if not isinstance(strong_hashes, Mapping):
                raise ValueError("catalog snapshot has no strong front hashes")
            for split in SPLITS:
                raw_points = snapshot.get(split)
                if (
                    isinstance(raw_points, (str, bytes))
                    or not isinstance(raw_points, Sequence)
                ):
                    raise ValueError(
                        "catalog snapshot must contain both front sequences"
                    )
                hydrated_points: List[Dict[str, Any]] = []
                hash_points: List[Dict[str, Any]] = []
                for raw_point in raw_points:
                    if not isinstance(raw_point, Mapping):
                        raise ValueError("catalog snapshot point must be a mapping")
                    point = dict(raw_point)
                    raw_indices = point.pop("member_catalog_indices", None)
                    if (
                        isinstance(raw_indices, (str, bytes))
                        or not isinstance(raw_indices, Sequence)
                    ):
                        raise ValueError(
                            "catalog snapshot point has no membership indices"
                        )
                    indices: List[int] = []
                    for raw_index in raw_indices:
                        if isinstance(raw_index, np.generic):
                            raw_index = raw_index.item()
                        if isinstance(raw_index, bool) or not isinstance(
                            raw_index, int
                        ):
                            raise ValueError("catalog membership index is not an integer")
                        index = int(raw_index)
                        if index < 0 or index >= len(catalog_records):
                            raise ValueError("catalog membership index is out of range")
                        indices.append(index)
                    if indices != sorted(indices) or len(set(indices)) != len(indices):
                        raise ValueError(
                            "catalog membership indices must be sorted and unique"
                        )
                    point["member_solution_ids"] = [
                        catalog_solution_ids[index] for index in indices
                    ]
                    point["member_records"] = [
                        catalog_records[index] for index in indices
                    ]
                    hash_point = {
                        key: value
                        for key, value in point.items()
                        if key != "member_records"
                    }
                    hash_points.append(hash_point)
                    hydrated_points.append(point)
                observed_hash = FrontEvolutionRecorder._catalog_bound_front_hash(
                    hash_points,
                    catalog_semantic_sha256=catalog_semantic_sha256,
                )
                if observed_hash != str(strong_hashes.get(split, "")):
                    raise ValueError("catalog snapshot strong front hash mismatch")
                snapshot[split] = hydrated_points
    for snapshot in snapshots:
        if "front_full_state_sha256" in snapshot:
            _maps_from_snapshot(snapshot)
    return snapshots


def read_solution_record_catalog(
    path: Path,
    *,
    expected_run_fingerprint: Optional[str],
) -> List[Dict[str, Any]]:
    """Read and validate the shared immutable solution-record catalog."""

    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        required = {
            "schema_version",
            "run_fingerprint",
            "catalog_schema",
            "catalog_row_count",
            "catalog_semantic_sha256",
            "records_utf8",
            "record_offsets",
        }
        if set(data.files) != required:
            raise ValueError("solution catalog has unexpected arrays")
        fingerprints = np.asarray(data["run_fingerprint"], dtype=np.str_)
        schemas = np.asarray(data["catalog_schema"], dtype=np.str_)
        row_counts = np.asarray(data["catalog_row_count"], dtype=np.int64)
        semantic_hashes = np.asarray(
            data["catalog_semantic_sha256"], dtype=np.str_
        )
        if any(
            value.shape != (1,)
            for value in (fingerprints, schemas, row_counts, semantic_hashes)
        ):
            raise ValueError("solution catalog scalar metadata is malformed")
        if expected_run_fingerprint is not None and str(fingerprints[0]) != str(
            expected_run_fingerprint
        ):
            raise ValueError("solution catalog run fingerprint mismatch")
        if str(schemas[0]) != SOLUTION_CATALOG_SCHEMA:
            raise ValueError("unknown solution catalog schema")
        payload = np.asarray(data["records_utf8"], dtype=np.uint8).tobytes()
        offsets = np.asarray(data["record_offsets"], dtype=np.int64)
    if offsets.ndim != 1 or len(offsets) == 0 or int(offsets[0]) != 0:
        raise ValueError("invalid solution catalog offsets")
    if np.any(np.diff(offsets) < 0) or int(offsets[-1]) != len(payload):
        raise ValueError("solution catalog offsets do not match UTF-8 payload")
    records: List[Dict[str, Any]] = []
    for start, end in zip(offsets[:-1], offsets[1:]):
        record = json.loads(payload[int(start) : int(end)].decode("utf-8"))
        if not isinstance(record, Mapping):
            raise ValueError("solution catalog record must be a mapping")
        records.append(dict(record))
    if len(records) != int(row_counts[0]):
        raise ValueError("solution catalog row count mismatch")
    solution_ids = [str(record.get("solution_id", "")) for record in records]
    if (
        any(not solution_id for solution_id in solution_ids)
        or solution_ids != sorted(solution_ids)
        or len(set(solution_ids)) != len(solution_ids)
    ):
        raise ValueError("solution catalog IDs must be non-empty, sorted, and unique")
    if _sha256_json(records) != str(semantic_hashes[0]):
        raise ValueError("solution catalog semantic SHA-256 mismatch")
    forbidden_path = _forbidden_test_payload_path(
        records, path=SOLUTION_CATALOG_FILENAME
    )
    if forbidden_path is not None:
        raise ValueError(
            f"test payload is forbidden in solution catalog: {forbidden_path}"
        )
    return records


def _checkpoint_train_archive(
    snapshot: Mapping[str, Any],
    *,
    effective_rule_count: int,
) -> Tuple[Tuple[Dict[str, Any], ...], np.ndarray, np.ndarray]:
    """Restore every member of a checkpoint's train reporting archive."""

    train_front = snapshot.get(TRAIN)
    if (
        isinstance(train_front, (str, bytes))
        or not isinstance(train_front, Sequence)
    ):
        raise ValueError("checkpoint snapshot must contain a train-front sequence")

    records_by_id: Dict[str, Dict[str, Any]] = {}
    for point_index, point in enumerate(train_front):
        if not isinstance(point, Mapping):
            raise ValueError(f"train front point {point_index} must be a mapping")
        member_ids_raw = point.get("member_solution_ids")
        member_records_raw = point.get("member_records")
        if (
            isinstance(member_ids_raw, (str, bytes))
            or not isinstance(member_ids_raw, Sequence)
            or isinstance(member_records_raw, (str, bytes))
            or not isinstance(member_records_raw, Sequence)
        ):
            raise ValueError(
                "each train front point must contain member_solution_ids and "
                "member_records sequences"
            )
        member_ids = [str(value) for value in member_ids_raw]
        if len(set(member_ids)) != len(member_ids):
            raise ValueError("train front point contains duplicate member_solution_ids")
        if int(point.get("multiplicity", -1)) != len(member_ids):
            raise ValueError("train front multiplicity does not match its member IDs")

        point_records: Dict[str, Dict[str, Any]] = {}
        for record in member_records_raw:
            if not isinstance(record, Mapping):
                raise ValueError("train archive member record must be a mapping")
            copied = json.loads(_canonical_json(record))
            solution_id = str(copied.get("solution_id", ""))
            if not solution_id:
                raise ValueError("train archive member record has no solution_id")
            if solution_id in point_records:
                raise ValueError("train front point contains duplicate member records")
            point_records[solution_id] = copied
        if set(point_records) != set(member_ids):
            raise ValueError("train front member IDs and member records do not align")

        for solution_id, record in point_records.items():
            if solution_id in records_by_id:
                raise ValueError(
                    "a train archive solution appears at more than one coordinate"
                )
            records_by_id[solution_id] = record

    ordered_records = tuple(records_by_id[key] for key in sorted(records_by_id))
    rule_vectors = np.zeros(
        (len(ordered_records), effective_rule_count), dtype=np.uint8
    )
    train_solutions = np.zeros(
        (len(ordered_records), effective_rule_count + 2), dtype=np.float64
    )
    for row, record in enumerate(ordered_records):
        selected_raw = record.get("selected_rule_indices")
        if (
            isinstance(selected_raw, (str, bytes))
            or not isinstance(selected_raw, Sequence)
        ):
            raise ValueError("train archive member has no selected_rule_indices")
        selected: List[int] = []
        for raw_index in selected_raw:
            if isinstance(raw_index, np.generic):
                raw_index = raw_index.item()
            if isinstance(raw_index, bool) or not isinstance(raw_index, int):
                raise ValueError("selected rule indices must be integers")
            index = int(raw_index)
            if index < 0 or index >= effective_rule_count:
                raise ValueError("selected rule index is outside the effective rule pool")
            selected.append(index)
        if len(set(selected)) != len(selected):
            raise ValueError("selected rule indices must be unique")
        if int(record.get("rule_count", -1)) != len(selected):
            raise ValueError("member rule_count does not match selected_rule_indices")
        rule_vectors[row, selected] = 1

        expected_packed = np.packbits(
            rule_vectors[row], bitorder="little"
        ).tobytes().hex()
        if str(record.get("packed_rule_vector_hex", "")) != expected_packed:
            raise ValueError("packed rule vector does not match selected_rule_indices")

        objectives = record.get("objectives")
        if not isinstance(objectives, Mapping) or not isinstance(
            objectives.get(TRAIN), Mapping
        ):
            raise ValueError("train archive member has no train objective record")
        coordinate = _coordinate_from_payload(objectives[TRAIN])
        train_solutions[row, :effective_rule_count] = rule_vectors[row]
        train_solutions[row, -2] = float(coordinate.precision)
        train_solutions[row, -1] = float(coordinate.recall)

    return ordered_records, rule_vectors, train_solutions


def select_earliest_max_validation_checkpoint(
    checkpoint_snapshots: Sequence[Mapping[str, Any]],
    *,
    effective_rule_count: int,
) -> Dict[str, Any]:
    """Select a checkpoint using validation only and restore its train archive.

    ``checkpoint_snapshots`` must be supplied in the common checkpoint
    schedule's chronological order.  Hypervolume is computed exactly from the
    rational validation coordinates with reference point ``(0, 0)``.  The
    first checkpoint attaining the exact maximum is selected; no floating
    tolerance or test-set value participates in the decision.

    The returned ``train_archive_solutions`` matrix contains the binary rule
    vector followed by train precision and recall.  It is suitable for the
    benchmark's final, once-only test evaluation.
    """

    if isinstance(checkpoint_snapshots, (str, bytes)) or not isinstance(
        checkpoint_snapshots, Sequence
    ):
        raise TypeError("checkpoint_snapshots must be a sequence")
    if not checkpoint_snapshots:
        raise ValueError("checkpoint_snapshots must not be empty")
    if isinstance(effective_rule_count, bool) or not isinstance(
        effective_rule_count, int
    ):
        raise TypeError("effective_rule_count must be an integer")
    if effective_rule_count <= 0:
        raise ValueError("effective_rule_count must be positive")

    validation_hvs: List[Fraction] = []
    source_indices: List[int] = []
    previous_source = -1
    for position, snapshot in enumerate(checkpoint_snapshots):
        if not isinstance(snapshot, Mapping):
            raise ValueError(f"checkpoint snapshot {position} must be a mapping")
        raw_source = snapshot.get("evaluation_index")
        if isinstance(raw_source, bool) or not isinstance(raw_source, int):
            raise ValueError("checkpoint evaluation_index must be an integer")
        source = int(raw_source)
        if source < 0 or source < previous_source:
            raise ValueError(
                "checkpoint snapshots must be in non-decreasing chronological order"
            )
        previous_source = source
        source_indices.append(source)

        validation_front = snapshot.get(VALIDATION)
        if (
            isinstance(validation_front, (str, bytes))
            or not isinstance(validation_front, Sequence)
        ):
            raise ValueError(
                "checkpoint snapshot must contain a validation-front sequence"
            )
        coordinates: List[ExactCoordinate] = []
        for point_index, point in enumerate(validation_front):
            if not isinstance(point, Mapping):
                raise ValueError(
                    f"validation front point {point_index} must be a mapping"
                )
            try:
                coordinate = _coordinate_from_payload(point)
                # Force denominator and sign validation now instead of leaving
                # malformed coordinates to fail later during comparison.
                precision = coordinate.precision
                recall = coordinate.recall
            except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
                raise ValueError("invalid exact validation coordinate") from error
            if not (
                Fraction(0, 1) <= precision <= Fraction(1, 1)
                and Fraction(0, 1) <= recall <= Fraction(1, 1)
            ):
                raise ValueError("validation coordinates must lie in [0, 1]^2")
            coordinates.append(coordinate)
        validation_hvs.append(_exact_hypervolume(coordinates))

    maximum_hv = max(validation_hvs)
    selected_position = next(
        position
        for position, hypervolume in enumerate(validation_hvs)
        if hypervolume == maximum_hv
    )
    selected_snapshot = checkpoint_snapshots[selected_position]
    member_records, rule_vectors, train_solutions = _checkpoint_train_archive(
        selected_snapshot,
        effective_rule_count=effective_rule_count,
    )
    return {
        "checkpoint_position": int(selected_position),
        "source_event_index": int(source_indices[selected_position]),
        "validation_hv": float(maximum_hv),
        "validation_hv_exact_numerator": int(maximum_hv.numerator),
        "validation_hv_exact_denominator": int(maximum_hv.denominator),
        "train_archive_member_count": int(len(member_records)),
        "train_archive_member_records": member_records,
        "train_archive_rule_vectors": rule_vectors,
        "train_archive_solutions": train_solutions,
    }


__all__ = [
    "CATALOG_SNAPSHOT_ENCODING",
    "CATALOG_STRONG_HASH_SEMANTICS",
    "ExactCoordinate",
    "FrontEvolutionRecorder",
    "FrontRecorderConfig",
    "SOLUTION_CATALOG_FILENAME",
    "SOLUTION_CATALOG_SCHEMA",
    "effective_rule_pool_sha256",
    "read_front_events",
    "read_npz_snapshots",
    "read_solution_record_catalog",
    "replay_front_events",
    "select_earliest_max_validation_checkpoint",
]
