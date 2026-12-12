"""Core coverage and search primitives used by InTimeRS.

These functions define the local numerical operations used by the method:
objective evaluation from coverage, singleton construction, nondominated
filtering, and deterministic add-one-rule expansion.  They deliberately have
no dependency on a comparison-method implementation.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from pyroaring import BitMap


def objective_from_coverage(
    coverage: BitMap, positive_indices: BitMap
) -> tuple[float, float]:
    """Compute precision and recall for one covered-row set."""

    covered_count = len(coverage)
    positive_count = len(positive_indices)
    true_positive_count = coverage.intersection_cardinality(positive_indices)
    precision = true_positive_count / covered_count if covered_count else 0.0
    recall = true_positive_count / positive_count if positive_count else 0.0
    return float(precision), float(recall)


def init_singletons(
    train_rule_coverages: Sequence[BitMap],
    validation_rule_coverages: Sequence[BitMap],
    train_positive_indices: BitMap,
) -> tuple[np.ndarray, list[tuple[BitMap, BitMap]]]:
    """Create the one-rule search state and aligned train/validation coverages."""

    rule_count = len(train_rule_coverages)
    if rule_count == 0:
        raise ValueError("the frozen rule pool must not be empty")
    if rule_count != len(validation_rule_coverages):
        raise ValueError("train and validation rule coverages must align")

    decision_matrix = np.eye(rule_count, dtype=float)
    objective_matrix = np.empty((rule_count, 2), dtype=float)
    aligned_coverages: list[tuple[BitMap, BitMap]] = []
    for rule_index in range(rule_count):
        train_coverage = BitMap(train_rule_coverages[rule_index])
        validation_coverage = BitMap(validation_rule_coverages[rule_index])
        objective_matrix[rule_index] = objective_from_coverage(
            train_coverage, train_positive_indices
        )
        aligned_coverages.append((train_coverage, validation_coverage))
    return np.concatenate((decision_matrix, objective_matrix), axis=1), aligned_coverages


def _maximize_coordinates(values: np.ndarray, sense: Sequence[str]) -> np.ndarray:
    """Orient every objective so that larger values are preferred."""

    normalized_sense = tuple(str(item).lower() for item in sense)
    if len(normalized_sense) != values.shape[1]:
        raise ValueError("sense must specify one direction for each objective")
    signs: list[float] = []
    for direction in normalized_sense:
        if direction == "max":
            signs.append(1.0)
        elif direction == "min":
            signs.append(-1.0)
        else:
            raise ValueError("sense entries must be 'max' or 'min'")
    return values * np.asarray(signs, dtype=float)


def _nondominated_mask(objective_values: np.ndarray, sense: Sequence[str]) -> np.ndarray:
    """Return a stable mask with one representative for each Pareto coordinate."""

    oriented = _maximize_coordinates(objective_values, sense)
    point_count = len(oriented)
    mask = np.ones(point_count, dtype=bool)
    for candidate_index in range(point_count):
        candidate = oriented[candidate_index]
        for challenger_index in range(point_count):
            if challenger_index == candidate_index:
                continue
            challenger = oriented[challenger_index]
            no_worse = np.all(challenger >= candidate)
            strictly_better = np.any(challenger > candidate)
            if no_worse and strictly_better:
                mask[candidate_index] = False
                break
    # The search adapter restores decision-distinct rule sets that share a
    # retained coordinate.  Returning one stable representative here preserves
    # the primitive's compact archive contract and avoids repeated coordinates
    # in callers that do not carry coverage identity.
    seen_coordinates: set[tuple[float, ...]] = set()
    for row_index, is_nondominated in enumerate(mask):
        if not is_nondominated:
            continue
        coordinate = tuple(float(value) for value in oriented[row_index])
        if coordinate in seen_coordinates:
            mask[row_index] = False
        else:
            seen_coordinates.add(coordinate)
    return mask


def pareto_solutions(
    solutions: np.ndarray,
    objectives_num: int = 2,
    sense: Sequence[str] = ("max", "max"),
    ruleset_coverage: Sequence[BitMap] | None = None,
    positive_indices: BitMap | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate optional coverage objectives and retain nondominated rows.

    The final ``objectives_num`` columns are the objective coordinates.  Input
    order is preserved among retained rows.  Exact objective duplicates are
    represented once here; the InTimeRS search adapter restores
    decision-distinct solutions at retained coordinates before archive use.
    """

    evaluated = np.asarray(solutions, dtype=float)
    if evaluated.ndim != 2:
        raise ValueError("solutions must be a two-dimensional matrix")
    if objectives_num <= 0 or objectives_num > evaluated.shape[1]:
        raise ValueError("objectives_num must identify trailing objective columns")
    evaluated = np.array(evaluated, copy=True)
    if ruleset_coverage is not None:
        if positive_indices is None:
            raise ValueError("positive_indices is required with ruleset_coverage")
        if len(ruleset_coverage) != len(evaluated):
            raise ValueError("ruleset_coverage must align with solutions")
        if objectives_num != 2:
            raise ValueError("coverage evaluation supplies precision and recall")
        for row_index, coverage in enumerate(ruleset_coverage):
            evaluated[row_index, -2:] = objective_from_coverage(
                coverage, positive_indices
            )
    if len(evaluated) == 0:
        return evaluated, np.zeros(0, dtype=bool)
    mask = _nondominated_mask(evaluated[:, -objectives_num:], sense)
    return evaluated[mask], mask


def gen_next_solutions(
    solutions: np.ndarray,
    rule_coverage: Sequence[tuple[BitMap, BitMap]],
    ruleset_coverage: Sequence[tuple[BitMap, BitMap]],
    positive_indices: BitMap,
    n_process: int = 1,
) -> tuple[np.ndarray, list[tuple[BitMap, BitMap]]]:
    """Expand each parent by every absent rule in deterministic input order."""

    if int(n_process) != 1:
        raise ValueError("this reproducibility package supports n_process=1")
    parent_rows = np.asarray(solutions, dtype=float)
    if parent_rows.ndim != 2:
        raise ValueError("solutions must be a two-dimensional matrix")
    if len(parent_rows) != len(ruleset_coverage):
        raise ValueError("solutions and ruleset coverages must align")
    rule_count = len(rule_coverage)
    if parent_rows.shape[1] != rule_count + 2:
        raise ValueError("solution width does not match the frozen rule pool")

    children: list[np.ndarray] = []
    child_objectives: list[tuple[float, float]] = []
    child_coverages: list[tuple[BitMap, BitMap]] = []
    for parent_row, parent_coverage in zip(parent_rows, ruleset_coverage):
        parent_decision = parent_row[:-2]
        parent_train, parent_validation = parent_coverage
        for rule_index, (rule_train, rule_validation) in enumerate(rule_coverage):
            if parent_decision[rule_index] != 0:
                continue
            child_decision = parent_decision.copy()
            child_decision[rule_index] = 1.0
            child_train = parent_train | rule_train
            child_validation = parent_validation | rule_validation
            children.append(child_decision)
            child_objectives.append(
                objective_from_coverage(child_train, positive_indices)
            )
            child_coverages.append((child_train, child_validation))
    if not children:
        return np.empty((0, rule_count + 2), dtype=float), []
    return np.column_stack(
        (np.asarray(children, dtype=float), np.asarray(child_objectives, dtype=float))
    ), child_coverages


__all__ = [
    "gen_next_solutions",
    "init_singletons",
    "objective_from_coverage",
    "pareto_solutions",
]
