"""Quality-first parent selection for constructive Pareto rule-set search.

This module provides the submission-facing selector used by InTimeRS and is
also a drop-in-compatible alternative to :func:`select_risk_diverse_parents` with two
changes that are useful for development ablations:

* objective contributions are recomputed after every selected candidate,
  relative to the preceding archive augmented with the candidates already
  selected in the current batch; and
* most seats are reserved for candidates on the current training-objective
  front, while a frozen fraction remains available to objective-front-external
  candidates whose instance-level coverage may support different descendants.

The selector remains heuristic and makes no Pareto-completeness claim.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

try:
    from .risk_diversity_selector import (
        SelectionResult,
        nondominated_points,
        objective_from_coverage,
        rank_normalize,
        safe_hvc_batch_2d,
    )
except ImportError:  # Legacy script-style benchmark execution.
    from risk_diversity_selector import (  # type: ignore
        SelectionResult,
        nondominated_points,
        objective_from_coverage,
        rank_normalize,
        safe_hvc_batch_2d,
    )


EPS = 1e-12


@dataclass(frozen=True)
class _SeatPlan:
    requested: int
    objective_front: int
    archive_external: int


def _objective_points(values: Optional[np.ndarray]) -> np.ndarray:
    if values is None:
        return np.empty((0, 2), dtype=float)
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return np.empty((0, 2), dtype=float)
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError("objective values must be a two-dimensional matrix")
    points = np.asarray(array[:, -2:], dtype=float)
    if not np.all(np.isfinite(points)):
        raise ValueError("objective values must be finite")
    if np.any(points < 0.0) or np.any(points > 1.0):
        raise ValueError("precision-recall objectives must lie in [0, 1]")
    return points


def _validation_points(
    coverages: Sequence[Any], valid_pos_indices: Any
) -> np.ndarray:
    if not coverages:
        return np.empty((0, 2), dtype=float)
    points = [
        objective_from_coverage(coverage[1], valid_pos_indices)
        for coverage in coverages
    ]
    return np.asarray(points, dtype=float)


def _coverage_union(coverages: Sequence[Any]) -> Optional[Any]:
    """Return a non-mutating union that supports sets and roaring bitmaps."""

    if not coverages:
        return None
    first = coverages[0]
    union = first.copy() if hasattr(first, "copy") else set(first)
    for coverage in coverages[1:]:
        union = union | coverage
    return union


def _marginal_coverage_novelty(coverage: Any, reference_union: Optional[Any]) -> float:
    """Fraction of a candidate's train coverage absent from the current union."""

    candidate_size = len(coverage)
    if candidate_size == 0:
        return 0.0
    if reference_union is None:
        return 1.0
    if hasattr(coverage, "intersection_cardinality"):
        overlap = int(coverage.intersection_cardinality(reference_union))
    else:
        overlap = len(set(coverage).intersection(set(reference_union)))
    marginal = max(0, candidate_size - overlap)
    return float(np.clip(marginal / candidate_size, 0.0, 1.0))


def _component_summary(values: Sequence[float]) -> Dict[str, float]:
    array = np.asarray(values, dtype=float)
    if len(array) == 0:
        return {
            "min": 0.0,
            "q25": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "q75": 0.0,
            "max": 0.0,
        }
    return {
        "min": float(np.min(array)),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "mean": float(np.mean(array)),
        "q75": float(np.quantile(array, 0.75)),
        "max": float(np.max(array)),
    }


def _current_front_mask(
    candidate_points: np.ndarray, archive_points: np.ndarray
) -> np.ndarray:
    combined = (
        candidate_points
        if len(archive_points) == 0
        else np.vstack([archive_points, candidate_points])
    )
    front = nondominated_points(combined)
    front_coordinates = {
        tuple(float(value) for value in coordinate) for coordinate in front
    }
    return np.asarray(
        [
            tuple(float(value) for value in coordinate) in front_coordinates
            for coordinate in candidate_points
        ],
        dtype=bool,
    )


def _seat_plan(
    *,
    target: int,
    front_count: int,
    external_count: int,
    exploration_fraction: float,
) -> _SeatPlan:
    requested_external = int(
        math.floor(target * exploration_fraction + EPS)
    )
    external = min(requested_external, external_count)
    front = min(target - external, front_count)

    unfilled = target - front - external
    if unfilled:
        additional_front = min(unfilled, front_count - front)
        front += additional_front
        unfilled -= additional_front
    if unfilled:
        additional_external = min(unfilled, external_count - external)
        external += additional_external
        unfilled -= additional_external
    if unfilled:
        raise RuntimeError("candidate seat allocation failed to fill the batch")
    return _SeatPlan(
        requested=target,
        objective_front=front,
        archive_external=external,
    )


def select_quality_first_parents(
    solutions: np.ndarray,
    coverages: Sequence[Any],
    *,
    k: int,
    prev_solutions: Optional[np.ndarray],
    prev_coverages: Optional[Sequence[Any]],
    valid_pos_indices: Any,
    lambda_risk: float = 1.0,
    lambda_diversity: float = 0.25,
    exploration_fraction: float = 0.20,
    rank_scope: str = "all_remaining",
    diagnostic_top_l: int = 5,
    store_candidate_arrays: bool = False,
) -> SelectionResult:
    """Select parents with dynamic HVC and a frozen exploration quota.

    The call signature is compatible with ``select_risk_diverse_parents``;
    ``exploration_fraction`` is the only additional policy parameter.  A
    candidate is called *objective-front* when its training coordinate belongs
    to ``ND(previous archive union current candidates)``.  Other candidates are
    *archive-external* for seat-allocation purposes.

    For the default ``exploration_fraction=0.2``, floor(``k * fraction``) seats
    are reserved for archive-external candidates when available.  Objective-
    front seats are selected first.  If either group is too small, the other
    deterministically fills the unused seats.

    At every step, train and validation HVC are recomputed for all remaining
    candidates relative to the preceding archive plus candidates already
    selected in this batch.  Marginal coverage novelty is the fraction of a
    candidate's train coverage not contained in the union of preceding-archive
    and already-selected train coverages.
    """

    solutions = np.asarray(solutions, dtype=float)
    if solutions.ndim != 2:
        raise ValueError("solutions must be a two-dimensional matrix")
    coverages = tuple(coverages)
    if len(solutions) != len(coverages):
        raise ValueError("solutions and coverages must align")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError("k must be a positive integer")
    if not np.isfinite(lambda_risk) or lambda_risk < 0:
        raise ValueError("lambda_risk must be finite and non-negative")
    if not np.isfinite(lambda_diversity) or lambda_diversity < 0:
        raise ValueError("lambda_diversity must be finite and non-negative")
    if (
        not np.isfinite(exploration_fraction)
        or exploration_fraction < 0.0
        or exploration_fraction > 1.0
    ):
        raise ValueError("exploration_fraction must lie in [0, 1]")
    if rank_scope not in {"all_remaining", "eligible"}:
        raise ValueError(
            "rank_scope must be either 'all_remaining' or 'eligible'"
        )
    if (
        isinstance(diagnostic_top_l, bool)
        or not isinstance(diagnostic_top_l, (int, np.integer))
        or diagnostic_top_l < 0
    ):
        raise ValueError("diagnostic_top_l must be a non-negative integer")

    archive_solutions = (
        np.empty((0, solutions.shape[1]), dtype=float)
        if prev_solutions is None
        else np.asarray(prev_solutions, dtype=float)
    )
    if archive_solutions.ndim != 2 or archive_solutions.shape[1] != solutions.shape[1]:
        raise ValueError("prev_solutions must have the same width as solutions")
    archive_coverages = tuple(
        () if prev_coverages is None else prev_coverages
    )
    if len(archive_solutions) != len(archive_coverages):
        raise ValueError("prev_solutions and prev_coverages must align")

    if len(solutions) == 0:
        return SelectionResult(
            solutions=solutions.copy(),
            coverages=[],
            selected_indices=tuple(),
            diagnostics={
                "selector": "quality_first_dynamic_hvc_v1",
                "candidate_count": 0,
                "requested_k": int(k),
                "actual_selected_count": 0,
                "objective_front_candidate_count": 0,
                "archive_external_candidate_count": 0,
                "seat_plan": {
                    "requested": 0,
                    "objective_front": 0,
                    "archive_external": 0,
                },
                "selection_steps": [],
                "diagnostic_top_l": int(diagnostic_top_l),
                "candidate_arrays_stored": bool(store_candidate_arrays),
            },
        )

    candidate_train_points = _objective_points(solutions)
    archive_train_points = _objective_points(archive_solutions)
    candidate_valid_points = _validation_points(coverages, valid_pos_indices)
    archive_valid_points = _validation_points(
        archive_coverages, valid_pos_indices
    )
    front_mask = _current_front_mask(
        candidate_train_points, archive_train_points
    )
    target = min(int(k), len(solutions))
    plan = _seat_plan(
        target=target,
        front_count=int(np.sum(front_mask)),
        external_count=int(np.sum(~front_mask)),
        exploration_fraction=float(exploration_fraction),
    )

    selected: List[int] = []
    remaining = set(range(len(solutions)))
    selected_front = 0
    selected_external = 0
    steps: List[Dict[str, Any]] = []
    first_step_components: Optional[Mapping[str, np.ndarray]] = None

    while remaining and len(selected) < target:
        front_remaining = sorted(index for index in remaining if front_mask[index])
        external_remaining = sorted(
            index for index in remaining if not front_mask[index]
        )
        if selected_front < plan.objective_front and front_remaining:
            eligible = front_remaining
            seat_type = "objective_front"
        elif selected_external < plan.archive_external and external_remaining:
            eligible = external_remaining
            seat_type = "archive_external"
        elif front_remaining:
            eligible = front_remaining
            seat_type = "objective_front_fill"
        elif external_remaining:
            eligible = external_remaining
            seat_type = "archive_external_fill"
        else:
            break

        reference_train_points = archive_train_points
        reference_valid_points = archive_valid_points
        if selected:
            selected_array = np.asarray(selected, dtype=int)
            reference_train_points = (
                candidate_train_points[selected_array]
                if len(reference_train_points) == 0
                else np.vstack(
                    [reference_train_points, candidate_train_points[selected_array]]
                )
            )
            reference_valid_points = (
                candidate_valid_points[selected_array]
                if len(reference_valid_points) == 0
                else np.vstack(
                    [reference_valid_points, candidate_valid_points[selected_array]]
                )
            )

        scored_indices = eligible if rank_scope == "eligible" else sorted(remaining)
        remaining_indices = np.asarray(scored_indices, dtype=int)
        train_hvc_values = safe_hvc_batch_2d(
            candidate_train_points[remaining_indices], reference_train_points
        )
        valid_hvc_values = safe_hvc_batch_2d(
            candidate_valid_points[remaining_indices], reference_valid_points
        )
        train_rank_values = rank_normalize(train_hvc_values)
        valid_rank_values = rank_normalize(valid_hvc_values)
        risk_values = np.maximum(0.0, train_rank_values - valid_rank_values)

        reference_train_coverages = [coverage[0] for coverage in archive_coverages]
        reference_train_coverages.extend(coverages[index][0] for index in selected)
        coverage_union = _coverage_union(reference_train_coverages)
        novelty_values = np.asarray(
            [
                _marginal_coverage_novelty(coverages[index][0], coverage_union)
                for index in remaining_indices
            ],
            dtype=float,
        )
        score_values = (
            train_rank_values
            - float(lambda_risk) * risk_values
            + float(lambda_diversity) * novelty_values
        )

        if first_step_components is None:
            first_step_components = {
                "train_hvc": train_hvc_values.copy(),
                "valid_hvc": valid_hvc_values.copy(),
                "train_rank": train_rank_values.copy(),
                "valid_rank": valid_rank_values.copy(),
                "risk": risk_values.copy(),
                "marginal_coverage_novelty": novelty_values.copy(),
                "score": score_values.copy(),
            }

        position_by_index = {
            int(index): position
            for position, index in enumerate(remaining_indices.tolist())
        }
        candidate_rows = []
        for index in eligible:
            position = position_by_index[index]
            candidate_rows.append(
                {
                    "index": int(index),
                    "candidate_type": (
                        "objective_front" if front_mask[index] else "archive_external"
                    ),
                    "score": float(score_values[position]),
                    "train_hvc": float(train_hvc_values[position]),
                    "valid_hvc": float(valid_hvc_values[position]),
                    "train_rank": float(train_rank_values[position]),
                    "valid_rank": float(valid_rank_values[position]),
                    "risk": float(risk_values[position]),
                    "marginal_coverage_novelty": float(novelty_values[position]),
                    "rule_count": int(np.sum(solutions[index, :-2] > 0.5)),
                }
            )

        ranking_key = lambda row: (
            row["score"],
            row["valid_hvc"],
            row["train_hvc"],
            row["marginal_coverage_novelty"],
            -row["rule_count"],
            -row["index"],
        )
        chosen = max(candidate_rows, key=ranking_key)
        chosen_index = int(chosen["index"])
        selected.append(chosen_index)
        remaining.remove(chosen_index)
        if front_mask[chosen_index]:
            selected_front += 1
        else:
            selected_external += 1

        top_competitors = (
            sorted(candidate_rows, key=ranking_key, reverse=True)[:diagnostic_top_l]
            if diagnostic_top_l
            else []
        )
        steps.append(
            {
                "step": len(selected),
                "seat_type": seat_type,
                "selected_index": chosen_index,
                "selected": dict(chosen),
                "remaining_candidate_count_before_selection": int(
                    len(remaining_indices)
                ),
                "eligible_candidate_count": len(eligible),
                "reference_train_coordinate_count": int(
                    len(nondominated_points(reference_train_points))
                ),
                "reference_validation_coordinate_count": int(
                    len(nondominated_points(reference_valid_points))
                ),
                "remaining_component_summaries": {
                    "train_hvc": _component_summary(train_hvc_values),
                    "valid_hvc": _component_summary(valid_hvc_values),
                    "train_rank": _component_summary(train_rank_values),
                    "valid_rank": _component_summary(valid_rank_values),
                    "risk": _component_summary(risk_values),
                    "marginal_coverage_novelty": _component_summary(
                        novelty_values
                    ),
                    "score": _component_summary(score_values),
                },
                "top_competitors": top_competitors,
            }
        )

    diagnostics: Dict[str, Any] = {
        "selector": "quality_first_dynamic_hvc_v1",
        "candidate_count": len(solutions),
        "requested_k": int(k),
        "actual_selected_count": len(selected),
        "objective_front_candidate_count": int(np.sum(front_mask)),
        "archive_external_candidate_count": int(np.sum(~front_mask)),
        "exploration_fraction": float(exploration_fraction),
        "rank_scope": str(rank_scope),
        "seat_plan": {
            "requested": int(plan.requested),
            "objective_front": int(plan.objective_front),
            "archive_external": int(plan.archive_external),
        },
        "selected_objective_front_count": int(selected_front),
        "selected_archive_external_count": int(selected_external),
        "lambda_risk": float(lambda_risk),
        "lambda_diversity": float(lambda_diversity),
        "hvc_update": "recomputed_after_each_selection_against_archive_plus_selected",
        "novelty_definition": (
            "fraction_of_candidate_train_coverage_outside_union_of_"
            "archive_and_already_selected_train_coverages"
        ),
        "selection_steps": steps,
        "diagnostic_top_l": int(diagnostic_top_l),
        "candidate_arrays_stored": bool(store_candidate_arrays),
        "initial_component_summaries": {
            name: _component_summary(values)
            for name, values in (first_step_components or {}).items()
        },
    }
    if store_candidate_arrays:
        diagnostics["candidate_arrays"] = {
            "objective_front_mask": front_mask.tolist(),
            "candidate_train_points": candidate_train_points.tolist(),
            "candidate_validation_points": candidate_valid_points.tolist(),
            "initial_components": {
                name: np.asarray(values, dtype=float).tolist()
                for name, values in (first_step_components or {}).items()
            },
        }

    return SelectionResult(
        solutions=np.asarray(solutions[selected], dtype=float).copy(),
        coverages=[coverages[index] for index in selected],
        selected_indices=tuple(selected),
        diagnostics=diagnostics,
    )


__all__ = ["select_quality_first_parents"]
