"""Risk- and diversity-aware selection for Pareto rule-set expansion.

This module is self-contained and used only by the InTimeRS implementation.
It provides three properties needed by the paper implementation:

1. hypervolume contribution is computed by a safe before/after difference;
2. train HVC, validation HVC, and novelty are placed on comparable [0, 1]
   scales before they are combined;
3. every selected parent has an auditable component-level score trace.

The selector is heuristic.  It does not claim Pareto completeness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


EPS = 1e-12


@dataclass(frozen=True)
class SelectionResult:
    """Selected parents and component-level diagnostics."""

    solutions: np.ndarray
    coverages: List[Any]
    selected_indices: Tuple[int, ...]
    diagnostics: Dict[str, Any]


def _as_objective_points(values: Optional[np.ndarray]) -> np.ndarray:
    if values is None:
        return np.empty((0, 2), dtype=float)
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return np.empty((0, 2), dtype=float)
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError("objective values must be a two-dimensional array")
    points = np.asarray(array[:, -2:], dtype=float)
    if not np.all(np.isfinite(points)):
        raise ValueError("objective values must be finite")
    if np.any(points < 0.0) or np.any(points > 1.0):
        raise ValueError("precision-recall objective values must lie in [0, 1]")
    return points


def nondominated_points(points: np.ndarray) -> np.ndarray:
    """Return unique nondominated points for two maximisation objectives."""

    points = _as_objective_points(points)
    if len(points) == 0:
        return points

    points = np.unique(points, axis=0)
    keep = np.ones(len(points), dtype=bool)
    for i, point in enumerate(points):
        weakly_better = np.all(points >= point, axis=1)
        strictly_better = np.any(points > point, axis=1)
        if np.any(weakly_better & strictly_better):
            keep[i] = False
    return points[keep]


def hypervolume_2d(points: np.ndarray) -> float:
    """Compute maximisation HV in precision-recall space from reference (0, 0)."""

    front = nondominated_points(points)
    return _hypervolume_of_nondominated(front)


def _hypervolume_of_nondominated(front: np.ndarray) -> float:
    """Compute 2-D HV for a unique, already nondominated front."""

    if len(front) == 0:
        return 0.0

    # For a nondominated maximisation front, precision is non-increasing as
    # recall increases.  Stable sorting also makes duplicate recall handling
    # deterministic after duplicate points have been removed.
    order = np.argsort(front[:, 1], kind="stable")
    front = front[order]
    hv = 0.0
    last_recall = 0.0
    for precision, recall in front:
        recall = max(float(recall), last_recall)
        hv += max(0.0, float(precision)) * max(0.0, recall - last_recall)
        last_recall = recall
    return float(hv)


def safe_hvc_batch_2d(candidates: np.ndarray, front: np.ndarray) -> np.ndarray:
    """Return exact non-negative HVCs for several candidates.

    The reference front is filtered and sorted only once.  A two-objective
    maximisation front forms a monotone staircase: as recall increases,
    precision decreases.  Candidate HVC is therefore the area between the
    candidate rectangle and this staircase.  Prefix areas plus two binary
    searches evaluate that area without rebuilding and sorting a front for
    every candidate.
    """

    candidates = _as_objective_points(candidates)
    front = nondominated_points(front)
    if len(candidates) == 0:
        return np.empty(0, dtype=float)
    if len(front) == 0:
        return np.maximum(0.0, candidates[:, 0] * candidates[:, 1])

    order = np.argsort(front[:, 1], kind="stable")
    front = front[order]
    front_precision = front[:, 0]
    front_recall = front[:, 1]

    previous_recall = np.empty_like(front_recall)
    previous_recall[0] = 0.0
    previous_recall[1:] = front_recall[:-1]
    prefix_area = np.cumsum(
        front_precision * (front_recall - previous_recall)
    )

    candidate_precision = candidates[:, 0]
    candidate_recall = candidates[:, 1]

    # ``front_precision`` is non-increasing.  The first strictly lower
    # precision marks where a candidate can rise above the front envelope.
    first_lower = np.searchsorted(
        -front_precision,
        -candidate_precision,
        side="right",
    )
    gain_start_recall = np.zeros(len(candidates), dtype=float)
    has_predecessor = first_lower > 0
    gain_start_recall[has_predecessor] = front_recall[
        first_lower[has_predecessor] - 1
    ]

    # Integrate the front staircase from zero to each candidate's recall.
    clipped_recall = np.minimum(candidate_recall, front_recall[-1])
    interval = np.searchsorted(front_recall, clipped_recall, side="left")
    front_area_to_recall = np.empty(len(candidates), dtype=float)

    past_front = interval == len(front)
    front_area_to_recall[past_front] = prefix_area[-1]
    inside_front = ~past_front
    inside_interval = interval[inside_front]
    interval_start_recall = np.zeros(np.count_nonzero(inside_front), dtype=float)
    area_before_interval = np.zeros(np.count_nonzero(inside_front), dtype=float)
    not_first_interval = inside_interval > 0
    interval_start_recall[not_first_interval] = front_recall[
        inside_interval[not_first_interval] - 1
    ]
    area_before_interval[not_first_interval] = prefix_area[
        inside_interval[not_first_interval] - 1
    ]
    front_area_to_recall[inside_front] = (
        area_before_interval
        + front_precision[inside_interval]
        * (clipped_recall[inside_front] - interval_start_recall)
    )

    front_area_to_gain_start = np.zeros(len(candidates), dtype=float)
    front_area_to_gain_start[has_predecessor] = prefix_area[
        first_lower[has_predecessor] - 1
    ]

    contributions = np.zeros(len(candidates), dtype=float)
    can_gain = candidate_recall > gain_start_recall
    raw_gain = (
        candidate_precision[can_gain]
        * (candidate_recall[can_gain] - gain_start_recall[can_gain])
        - (
            front_area_to_recall[can_gain]
            - front_area_to_gain_start[can_gain]
        )
    )
    contributions[can_gain] = np.maximum(0.0, raw_gain)
    return contributions


def safe_hvc_2d(candidate: Sequence[float], front: np.ndarray) -> float:
    """Return a numerically safe non-negative HVC for one candidate."""

    candidate = np.asarray(candidate, dtype=float).reshape(1, -1)
    return float(safe_hvc_batch_2d(candidate, front)[0])


def objective_from_coverage(coverage: Any, positive_indices: Any) -> Tuple[float, float]:
    """Compute precision and recall from an iterable/bitmap coverage."""

    covered_count = len(coverage)
    positive_count = len(positive_indices)
    if hasattr(coverage, "intersection_cardinality"):
        true_positive = coverage.intersection_cardinality(positive_indices)
    else:
        true_positive = len(set(coverage).intersection(set(positive_indices)))
    precision = true_positive / covered_count if covered_count > 0 else 0.0
    recall = true_positive / positive_count if positive_count > 0 else 0.0
    return float(precision), float(recall)


def rank_normalize(values: Sequence[float]) -> np.ndarray:
    """Map values to [0, 1] by their empirical rank with deterministic ties.

    Rank scaling is used instead of max scaling because late-round HVC values
    can differ by several orders of magnitude and may contain one large outlier.
    """

    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError("rank_normalize expects a one-dimensional sequence")
    if len(values) == 0:
        return values.copy()
    if not np.all(np.isfinite(values)):
        raise ValueError("rank_normalize expects finite values")

    unique = np.unique(values)
    if len(unique) == 1:
        return np.full(len(values), 0.5, dtype=float)
    ranks = {value: rank / (len(unique) - 1) for rank, value in enumerate(unique)}
    return np.asarray([ranks[value] for value in values], dtype=float)


def jaccard_similarity(left: Any, right: Any) -> float:
    union = left | right
    denominator = len(union)
    if denominator == 0:
        return 0.0
    if hasattr(left, "intersection_cardinality"):
        intersection = left.intersection_cardinality(right)
    else:
        intersection = len(set(left).intersection(set(right)))
    return float(intersection / denominator)


def _validation_front(prev_coverages: Sequence[Any], valid_pos_indices: Any) -> np.ndarray:
    if not prev_coverages:
        return np.empty((0, 2), dtype=float)
    points = [
        objective_from_coverage(coverage[1], valid_pos_indices)
        for coverage in prev_coverages
    ]
    return nondominated_points(np.asarray(points, dtype=float))


def select_risk_diverse_parents(
    solutions: np.ndarray,
    coverages: Sequence[Any],
    *,
    k: int,
    prev_solutions: Optional[np.ndarray],
    prev_coverages: Optional[Sequence[Any]],
    valid_pos_indices: Any,
    lambda_risk: float = 1.0,
    lambda_diversity: float = 0.25,
    diagnostic_top_l: int = 5,
    store_candidate_arrays: bool = False,
) -> SelectionResult:
    """Select up to ``k`` expansion parents with risk/diversity-aware HVC.

    ``solutions`` must store training precision and recall in its last two
    columns.  Each coverage item must be ``(train_coverage, valid_coverage)``.
    """

    solutions = np.asarray(solutions, dtype=float)
    if solutions.ndim != 2:
        raise ValueError("solutions must be a two-dimensional array")
    if len(solutions) != len(coverages):
        raise ValueError("solutions and coverages must have the same length")
    if k <= 0:
        raise ValueError("k must be positive")
    if lambda_risk < 0 or lambda_diversity < 0:
        raise ValueError("selector weights must be non-negative")
    if diagnostic_top_l < 0:
        raise ValueError("diagnostic_top_l must be non-negative")
    if len(solutions) == 0:
        return SelectionResult(
            solutions=solutions.copy(),
            coverages=[],
            selected_indices=tuple(),
            diagnostics={
                "candidate_count": 0,
                "component_summaries": {},
                "selection_steps": [],
                "diagnostic_top_l": int(diagnostic_top_l),
                "candidate_arrays_stored": bool(store_candidate_arrays),
            },
        )

    train_front = _as_objective_points(prev_solutions)
    valid_front = _validation_front(list(prev_coverages or []), valid_pos_indices)

    train_hvc = safe_hvc_batch_2d(solutions[:, -2:], train_front)
    candidate_valid_points = np.asarray(
        [objective_from_coverage(coverage[1], valid_pos_indices) for coverage in coverages],
        dtype=float,
    )
    valid_hvc = safe_hvc_batch_2d(candidate_valid_points, valid_front)

    train_rank = rank_normalize(train_hvc)
    valid_rank = rank_normalize(valid_hvc)
    risk = np.maximum(0.0, train_rank - valid_rank)

    selected: List[int] = []
    remaining = set(range(len(solutions)))
    steps: List[Dict[str, Any]] = []

    while remaining and len(selected) < min(k, len(solutions)):
        candidate_rows = []
        for index in sorted(remaining):
            if selected:
                max_similarity = max(
                    jaccard_similarity(coverages[index][0], coverages[j][0])
                    for j in selected
                )
                novelty = 1.0 - max_similarity
            else:
                # A constant first-step novelty would not affect ranking.  Zero
                # makes that fact explicit in diagnostics.
                novelty = 0.0

            score = (
                train_rank[index]
                - lambda_risk * risk[index]
                + lambda_diversity * novelty
            )
            candidate_rows.append(
                {
                    "index": int(index),
                    "score": float(score),
                    "train_hvc": float(train_hvc[index]),
                    "valid_hvc": float(valid_hvc[index]),
                    "train_rank": float(train_rank[index]),
                    "valid_rank": float(valid_rank[index]),
                    "risk": float(risk[index]),
                    "novelty": float(novelty),
                    "rule_count": int(np.sum(solutions[index, :-2] > 0.5)),
                }
            )

        # Deterministic tie breaking: score, validation HVC, training HVC,
        # fewer rules, then lower stable input index.
        ranking_key = lambda row: (
            row["score"],
            row["valid_hvc"],
            row["train_hvc"],
            -row["rule_count"],
            -row["index"],
        )
        best = max(candidate_rows, key=ranking_key)
        best_index = int(best["index"])
        selected.append(best_index)
        remaining.remove(best_index)
        top_competitors = (
            sorted(candidate_rows, key=ranking_key, reverse=True)[:diagnostic_top_l]
            if diagnostic_top_l
            else []
        )
        steps.append(
            {
                "selected_index": best_index,
                "selected": dict(best),
                "remaining_candidate_count": len(candidate_rows),
                "top_competitors": top_competitors,
            }
        )

    selected_solutions = solutions[selected].copy()
    selected_coverages = [coverages[index] for index in selected]
    def component_summary(values: np.ndarray) -> Dict[str, float]:
        return {
            "min": float(np.min(values)),
            "q25": float(np.quantile(values, 0.25)),
            "median": float(np.median(values)),
            "mean": float(np.mean(values)),
            "q75": float(np.quantile(values, 0.75)),
            "max": float(np.max(values)),
        }

    diagnostics = {
        "candidate_count": len(solutions),
        "component_summaries": {
            "train_hvc": component_summary(train_hvc),
            "valid_hvc": component_summary(valid_hvc),
            "train_rank": component_summary(train_rank),
            "valid_rank": component_summary(valid_rank),
            "risk": component_summary(risk),
        },
        "selection_steps": steps,
        "lambda_risk": float(lambda_risk),
        "lambda_diversity": float(lambda_diversity),
        "diagnostic_top_l": int(diagnostic_top_l),
        "candidate_arrays_stored": bool(store_candidate_arrays),
    }
    if store_candidate_arrays:
        diagnostics["candidate_arrays"] = {
            "train_hvc": train_hvc.tolist(),
            "valid_hvc": valid_hvc.tolist(),
            "train_rank": train_rank.tolist(),
            "valid_rank": valid_rank.tolist(),
            "risk": risk.tolist(),
            "candidate_valid_points": candidate_valid_points.tolist(),
        }
    return SelectionResult(
        solutions=selected_solutions,
        coverages=selected_coverages,
        selected_indices=tuple(selected),
        diagnostics=diagnostics,
    )
