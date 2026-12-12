"""Build JSON-safe final-front artifacts for Pareto rule-set experiments.

The two artifact levels produced here have deliberately different semantics:

``checkpoint_solutions``
    Contains one record for every rule set supplied by the selected search
    checkpoint.  These records are never removed by Pareto filtering.

``pareto_fronts``
    Contains objective coordinates only.  Train, validation, and test fronts
    are filtered independently because a rule set can be nondominated on one
    split and dominated on another.  Duplicate coordinates are stably
    collapsed, while all checkpoint indices represented by each coordinate
    remain available in ``equivalent_checkpoint_indices``.

Training precision and recall are read from the final two columns of each
solution.  Validation objectives are recomputed from the aligned validation
coverage bitmap.  Test coverage is reconstructed by taking the union of the
test coverages of all rules selected by the solution decision vector.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Dict, List, Tuple

import numpy as np


SPLITS: Tuple[str, ...] = ("train", "validation", "test")


def _json_scalar(value: Any, *, field_name: str) -> Any:
    """Convert a scalar identifier to a value accepted by ``json.dumps``."""

    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError(f"{field_name} must be finite")
        return float(value)
    raise TypeError(
        f"{field_name} must be a JSON scalar (str, int, float, bool, or None)"
    )


def _index_set(values: Any, *, field_name: str) -> set[int]:
    """Materialise a bitmap/iterable as a validated set of row indices."""

    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{field_name} must be an iterable of integer indices")
    result: set[int] = set()
    for raw_index in values:
        if isinstance(raw_index, np.generic):
            raw_index = raw_index.item()
        if isinstance(raw_index, bool) or not isinstance(raw_index, int):
            raise TypeError(f"{field_name} must contain only integer indices")
        if raw_index < 0:
            raise ValueError(f"{field_name} must not contain negative indices")
        result.add(int(raw_index))
    return result


def _objective_from_coverage(
    covered_indices: set[int], positive_indices: set[int]
) -> Tuple[float, float]:
    true_positives = len(covered_indices.intersection(positive_indices))
    precision = true_positives / len(covered_indices) if covered_indices else 0.0
    recall = true_positives / len(positive_indices) if positive_indices else 0.0
    return float(precision), float(recall)


def _coverage_stats(
    covered_indices: set[int],
    positive_indices: set[int],
    split_size: int | None,
) -> Dict[str, Any]:
    true_positives = len(covered_indices.intersection(positive_indices))
    payload: Dict[str, Any] = {
        "covered_count": len(covered_indices),
        "true_positive_count": true_positives,
        "false_positive_count": len(covered_indices) - true_positives,
        "positive_count": len(positive_indices),
    }
    if split_size is not None:
        payload["split_size"] = int(split_size)
        payload["coverage_ratio"] = (
            len(covered_indices) / split_size if split_size else 0.0
        )
    return payload


def _pairwise_jaccard_summary(
    coverages: Sequence[set[int]],
    *,
    max_pairs: int = 50_000,
    seed: int = 0,
) -> Dict[str, Any]:
    if len(coverages) < 2:
        return {"mean_jaccard": 0.0, "pairs_used": 0, "exact": True, "seed": seed}
    n = len(coverages)
    total_pairs = n * (n - 1) // 2
    exact = total_pairs <= max_pairs
    if exact:
        pairs = (
            (left, right)
            for left in range(n)
            for right in range(left + 1, n)
        )
        pairs_used = total_pairs
    else:
        rng = np.random.default_rng(seed)
        left = rng.integers(0, n, size=max_pairs)
        offsets = rng.integers(1, n, size=max_pairs)
        right = (left + offsets) % n
        pairs = zip(left.tolist(), right.tolist())
        pairs_used = max_pairs
    total = 0.0
    for left, right in pairs:
        union = coverages[left].union(coverages[right])
        total += (
            len(coverages[left].intersection(coverages[right])) / len(union)
            if union
            else 0.0
        )
    return {
        "mean_jaccard": float(total / pairs_used) if pairs_used else 0.0,
        "pairs_used": int(pairs_used),
        "total_possible_pairs": int(total_pairs),
        "exact": bool(exact),
        "seed": int(seed),
    }


def _validate_probability(value: float, *, field_name: str) -> float:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{field_name} must be finite")
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{field_name} must lie in [0, 1], got {value!r}")
    # Avoid serialising negative zero if an upstream computation produced it.
    return 0.0 if value == 0.0 else value


def _is_nondominated(coordinates: Sequence[Tuple[float, float]]) -> List[bool]:
    """Return maximisation nondominance flags in input order."""

    flags: List[bool] = []
    for index, point in enumerate(coordinates):
        dominated = False
        for other_index, other in enumerate(coordinates):
            if other_index == index:
                continue
            weakly_better = other[0] >= point[0] and other[1] >= point[1]
            strictly_better = other[0] > point[0] or other[1] > point[1]
            if weakly_better and strictly_better:
                dominated = True
                break
        flags.append(not dominated)
    return flags


def _front_payload(
    checkpoint_records: Sequence[Mapping[str, Any]], split: str
) -> Dict[str, Any]:
    coordinates = [
        (
            float(record["objectives"][split]["precision"]),
            float(record["objectives"][split]["recall"]),
        )
        for record in checkpoint_records
    ]
    nondominated = _is_nondominated(coordinates)

    # Dict insertion order gives stable first-occurrence deduplication.  The
    # membership lists retain the fact that several rule sets share a point.
    coordinate_members: Dict[Tuple[float, float], List[int]] = {}
    for checkpoint_index, (coordinate, keep) in enumerate(
        zip(coordinates, nondominated)
    ):
        if keep:
            coordinate_members.setdefault(coordinate, []).append(checkpoint_index)

    unique_coordinates = list(coordinate_members)
    return {
        "coordinates": [list(coordinate) for coordinate in unique_coordinates],
        "representative_checkpoint_indices": [
            coordinate_members[coordinate][0] for coordinate in unique_coordinates
        ],
        "equivalent_checkpoint_indices": [
            coordinate_members[coordinate] for coordinate in unique_coordinates
        ],
        "min_rule_representative_checkpoint_indices": [
            min(
                coordinate_members[coordinate],
                key=lambda index: (
                    int(checkpoint_records[index]["rule_count"]), index
                ),
            )
            for coordinate in unique_coordinates
        ],
    }


def build_final_front_artifacts(
    opt_solutions: Any,
    opt_coverages: Sequence[Any],
    valid_pos_indices: Any,
    rule_id_list: Sequence[Any],
    test_rule_coverage: Mapping[Any, Any],
    test_pos_indices: Any,
    *,
    train_pos_indices: Any = None,
    split_sizes: Mapping[str, int] | None = None,
) -> Dict[str, Any]:
    """Create checkpoint records and split-specific Pareto-front coordinates.

    Parameters
    ----------
    opt_solutions:
        Two-dimensional array with one decision column per entry in
        ``rule_id_list`` and final columns ``(train_precision, train_recall)``.
        A decision value greater than 0.5 means that the rule is selected.
    opt_coverages:
        Sequence aligned with ``opt_solutions``.  Every entry must be a
        ``(train_coverage, validation_coverage)`` pair.  The train bitmap is
        validated for shape consistency; training objectives remain those
        stored in ``opt_solutions`` because train positive indices are not an
        input to this export function.
    valid_pos_indices, test_pos_indices:
        Positive-row indices for their respective split.
    rule_id_list:
        Rule identifiers corresponding to the decision-vector columns.
    test_rule_coverage:
        Mapping from every rule identifier to its test-row coverage.  Missing
        rules are rejected rather than silently producing an incorrect front.

    Returns
    -------
    dict
        A JSON-serialisable payload with unfiltered ``checkpoint_solutions``
        and independently filtered ``pareto_fronts`` for all three splits.
    """

    if isinstance(rule_id_list, (str, bytes)) or not isinstance(
        rule_id_list, Sequence
    ):
        raise TypeError("rule_id_list must be a sequence")
    original_rule_ids = list(rule_id_list)
    json_rule_ids: List[Any] = []
    seen_rule_ids: set[Any] = set()
    for rule_index, rule_id in enumerate(original_rule_ids):
        try:
            hash(rule_id)
        except TypeError as exc:
            raise TypeError(f"rule_id_list[{rule_index}] must be hashable") from exc
        if rule_id in seen_rule_ids:
            raise ValueError(f"rule_id_list contains duplicate identifier {rule_id!r}")
        seen_rule_ids.add(rule_id)
        json_rule_ids.append(
            _json_scalar(rule_id, field_name=f"rule_id_list[{rule_index}]")
        )

    if not isinstance(test_rule_coverage, Mapping):
        raise TypeError("test_rule_coverage must be a mapping")
    missing_test_rules = [
        rule_id for rule_id in original_rule_ids if rule_id not in test_rule_coverage
    ]
    if missing_test_rules:
        raise ValueError(
            "test_rule_coverage is missing rule identifiers: "
            + ", ".join(repr(rule_id) for rule_id in missing_test_rules)
        )

    solutions = np.asarray(opt_solutions, dtype=float)
    expected_columns = len(original_rule_ids) + 2
    if solutions.ndim != 2:
        raise ValueError("opt_solutions must be a two-dimensional array")
    if solutions.shape[1] != expected_columns:
        raise ValueError(
            "opt_solutions must contain exactly one decision column per rule "
            f"plus precision and recall ({expected_columns} columns expected, "
            f"got {solutions.shape[1]})"
        )
    if not np.all(np.isfinite(solutions)):
        raise ValueError("opt_solutions must contain only finite values")

    if isinstance(opt_coverages, (str, bytes)) or not isinstance(
        opt_coverages, Sequence
    ):
        raise TypeError("opt_coverages must be a sequence")
    if len(opt_coverages) != solutions.shape[0]:
        raise ValueError(
            "opt_coverages must have one entry per row in opt_solutions"
        )

    decisions = solutions[:, : len(original_rule_ids)]
    if decisions.size and (np.any(decisions < 0.0) or np.any(decisions > 1.0)):
        raise ValueError("solution decision values must lie in [0, 1]")

    valid_positives = _index_set(
        valid_pos_indices, field_name="valid_pos_indices"
    )
    test_positives = _index_set(test_pos_indices, field_name="test_pos_indices")
    train_positives = (
        None
        if train_pos_indices is None
        else _index_set(train_pos_indices, field_name="train_pos_indices")
    )
    sizes = dict(split_sizes or {})
    for split, size in sizes.items():
        if split not in SPLITS:
            raise ValueError(f"unknown split size key: {split!r}")
        if not isinstance(size, (int, np.integer)) or size < 0:
            raise ValueError("split sizes must be non-negative integers")
    positive_sets = {
        "train": train_positives,
        "validation": valid_positives,
        "test": test_positives,
    }
    for split, positives in positive_sets.items():
        if (
            positives is not None
            and split in sizes
            and positives
            and max(positives) >= sizes[split]
        ):
            raise ValueError(
                f"{split} positive indices contain an index outside split_size"
            )
    test_coverages = {
        rule_id: _index_set(
            test_rule_coverage[rule_id],
            field_name=f"test_rule_coverage[{rule_id!r}]",
        )
        for rule_id in original_rule_ids
    }

    checkpoint_records: List[Dict[str, Any]] = []
    checkpoint_coverages: Dict[str, List[set[int]]] = {
        split: [] for split in SPLITS
    }
    for checkpoint_index, solution in enumerate(solutions):
        coverage_pair = opt_coverages[checkpoint_index]
        if isinstance(coverage_pair, (str, bytes)) or not isinstance(
            coverage_pair, Sequence
        ) or len(coverage_pair) != 2:
            raise ValueError(
                f"opt_coverages[{checkpoint_index}] must be a "
                "(train_coverage, validation_coverage) pair"
            )
        # Materialise both members so malformed train coverages are not hidden
        # even though only validation coverage is needed for recomputation.
        train_coverage = _index_set(
            coverage_pair[0],
            field_name=f"opt_coverages[{checkpoint_index}][0]",
        )
        validation_coverage = _index_set(
            coverage_pair[1],
            field_name=f"opt_coverages[{checkpoint_index}][1]",
        )

        selected_rule_indices = np.flatnonzero(
            solution[: len(original_rule_ids)] > 0.5
        ).tolist()
        selected_rule_ids = [json_rule_ids[index] for index in selected_rule_indices]

        test_coverage: set[int] = set()
        for rule_index in selected_rule_indices:
            test_coverage.update(test_coverages[original_rule_ids[rule_index]])

        train_precision = _validate_probability(
            solution[-2],
            field_name=f"opt_solutions[{checkpoint_index}].train_precision",
        )
        train_recall = _validate_probability(
            solution[-1],
            field_name=f"opt_solutions[{checkpoint_index}].train_recall",
        )
        validation_precision, validation_recall = _objective_from_coverage(
            validation_coverage, valid_positives
        )
        test_precision, test_recall = _objective_from_coverage(
            test_coverage, test_positives
        )
        checkpoint_coverages["train"].append(train_coverage)
        checkpoint_coverages["validation"].append(validation_coverage)
        checkpoint_coverages["test"].append(test_coverage)
        for split, coverage in (
            ("train", train_coverage),
            ("validation", validation_coverage),
            ("test", test_coverage),
        ):
            if split in sizes and coverage and max(coverage) >= sizes[split]:
                raise ValueError(
                    f"{split} coverage contains an index outside split_size"
                )

        coverage_statistics = {
            "validation": _coverage_stats(
                validation_coverage,
                valid_positives,
                sizes.get("validation"),
            ),
            "test": _coverage_stats(
                test_coverage,
                test_positives,
                sizes.get("test"),
            ),
        }
        if train_positives is not None:
            recomputed_train = _objective_from_coverage(
                train_coverage, train_positives
            )
            if not np.allclose(
                recomputed_train,
                (train_precision, train_recall),
                rtol=1e-10,
                atol=1e-12,
            ):
                raise ValueError(
                    "stored train objectives do not match aligned train coverage"
                )
            coverage_statistics["train"] = _coverage_stats(
                train_coverage,
                train_positives,
                sizes.get("train"),
            )

        checkpoint_records.append(
            {
                "checkpoint_index": checkpoint_index,
                "selected_rule_ids": selected_rule_ids,
                "rule_count": len(selected_rule_indices),
                "coverage_statistics": coverage_statistics,
                "objectives": {
                    "train": {
                        "precision": train_precision,
                        "recall": train_recall,
                    },
                    "validation": {
                        "precision": validation_precision,
                        "recall": validation_recall,
                    },
                    "test": {
                        "precision": test_precision,
                        "recall": test_recall,
                    },
                },
            }
        )

    pareto_fronts = {
        split: _front_payload(checkpoint_records, split) for split in SPLITS
    }
    return {
        "schema_version": 1,
        "objective_order": ["precision", "recall"],
        "semantics": {
            "checkpoint_solutions": (
                "one record per input checkpoint rule set; not Pareto filtered"
            ),
            "pareto_fronts": (
                "independently nondominated and stably coordinate-deduplicated "
                "within each split"
            ),
        },
        "checkpoint_solutions": checkpoint_records,
        "coverage_overlap": {
            "checkpoint_archive": {
                split: _pairwise_jaccard_summary(checkpoint_coverages[split])
                for split in SPLITS
            },
            "split_front_min_rule_representatives": {
                split: _pairwise_jaccard_summary(
                    [
                        checkpoint_coverages[split][index]
                        for index in pareto_fronts[split][
                            "min_rule_representative_checkpoint_indices"
                        ]
                    ]
                )
                for split in SPLITS
            },
        },
        "pareto_fronts": pareto_fronts,
    }


__all__ = ["build_final_front_artifacts"]
