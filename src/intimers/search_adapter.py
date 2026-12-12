"""Adapter from binary rule-set data structures to InTimeRS control.

The generic loop in :mod:`bandit_automining.contextual_search` deliberately
knows nothing about how rule sets are represented.  This module supplies the
The adapter keeps the following two collections distinct:

``output archive``
    The training-objective nondominated solutions found so far.  It is
    reconstructed as ``ND(reference archive union expansion candidates)``.

``expansion candidate pool``
    All unique rule sets generated at the current depth, including candidates
    that are tied or dominated in the current objective space.  Keeping these
    candidates does not imply Pareto completeness; it prevents the adapter
    from silently reintroducing objective-only pruning before the selector is
    called.

One transition consequently has the following state semantics.  Before the
transition, ``front_*`` stores the output archive from the preceding depth and
``candidate_*`` stores all unique candidates generated at the current depth.
The current output archive is their nondominated union.  After expansion, the
next reference is that current archive and the next candidate pool is the full
set of unique children.  Validation hypervolume is always recomputed from the
validation coverage aligned with the *training* output archive.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Sequence, Tuple

import numpy as np

if TYPE_CHECKING:
    from .front_evolution import FrontEvolutionRecorder

try:  # Package imports used by tests and ``python -m`` execution.
    from .contextual_controller import ContextualLinUCBController
    from .contextual_search import (
        CommitmentConfig,
        EXPANSION_ACTIONS,
        DeterministicStopper,
        EvaluationResult,
        ExpansionResult,
        RewardConfig,
        SearchResult,
        SearchState,
        StopConfig,
        distinct_effective_width_actions,
        run_contextual_search,
        validate_expansion_actions,
    )
    from .risk_diversity_selector import (
        hypervolume_2d,
        jaccard_similarity,
        nondominated_points,
        objective_from_coverage,
        safe_hvc_batch_2d,
    )
except ImportError:  # Legacy script-style benchmark execution.
    from contextual_controller import ContextualLinUCBController  # type: ignore
    from contextual_search import (  # type: ignore
        CommitmentConfig,
        EXPANSION_ACTIONS,
        DeterministicStopper,
        EvaluationResult,
        ExpansionResult,
        RewardConfig,
        SearchResult,
        SearchState,
        StopConfig,
        distinct_effective_width_actions,
        run_contextual_search,
        validate_expansion_actions,
    )
    from risk_diversity_selector import (  # type: ignore
        hypervolume_2d,
        jaccard_similarity,
        nondominated_points,
        objective_from_coverage,
        safe_hvc_batch_2d,
    )


CONTEXT_DIM = 7
EPS = 1e-12
REMAINING_HV_FLOOR = 0.01
DEFAULT_RULE_PROPOSAL_SCALARIZATIONS: Tuple[Tuple[float, float], ...] = (
    (1.0, 0.0),
    (0.9, 0.1),
    (0.8, 0.2),
    (0.75, 0.25),
    (0.5, 0.5),
)


ParetoFunction = Callable[..., Tuple[np.ndarray, Sequence[bool]]]
GenerateFunction = Callable[..., Tuple[np.ndarray, Sequence[Any]]]


@dataclass(frozen=True)
class SearchPrimitives:
    """Low-level Pareto filtering and add-one expansion functions."""

    pareto_solutions: ParetoFunction
    gen_next_solutions: GenerateFunction


def load_search_primitives() -> SearchPrimitives:
    """Load the self-contained primitives shipped with this supplement."""

    from .search_primitives import gen_next_solutions, pareto_solutions

    return SearchPrimitives(
        pareto_solutions=pareto_solutions,
        gen_next_solutions=gen_next_solutions,
    )


def _coerce_solution_matrix(values: np.ndarray, *, columns: Optional[int] = None) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise ValueError("solutions must be a two-dimensional matrix")
    if columns is not None and array.shape[1] != columns:
        raise ValueError(
            f"solutions must have {columns} columns, got {array.shape[1]}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("solutions must contain only finite values")
    return np.array(array, dtype=float, copy=True)


def _empty_solutions(columns: int) -> np.ndarray:
    return np.empty((0, columns), dtype=float)


def _rule_vector_key(solution: np.ndarray) -> bytes:
    """Return a compact deterministic key for the binary rule vector.

    Packing the 500 Boolean rule indicators avoids repeatedly constructing
    500-element Python tuples during archive updates.  Big-endian bit packing
    preserves the lexicographic order of the original Boolean tuple, including
    for the final padded byte, so deterministic tie-breaking is unchanged.
    """

    return np.packbits(
        np.asarray(solution[:-2], dtype=float) > 0.5,
        bitorder="big",
    ).tobytes()


def _stable_unique_rule_sets(
    solutions: np.ndarray,
    coverages: Sequence[Any],
) -> tuple[np.ndarray, tuple[Any, ...], tuple[int, ...]]:
    """Stable deduplication by binary rule-selection vector."""

    solutions = _coerce_solution_matrix(solutions)
    coverages = tuple(coverages)
    if len(solutions) != len(coverages):
        raise ValueError("solutions and coverages must align")
    seen: set[bytes] = set()
    indices = []
    for index, solution in enumerate(solutions):
        key = _rule_vector_key(solution)
        if key not in seen:
            seen.add(key)
            indices.append(index)
    if not indices:
        return _empty_solutions(solutions.shape[1]), tuple(), tuple()
    selected = tuple(indices)
    return (
        np.asarray(solutions[list(selected)], dtype=float),
        tuple(coverages[index] for index in selected),
        selected,
    )


def _nondominated_aligned(
    solutions: np.ndarray,
    coverages: Sequence[Any],
    pareto_fn: ParetoFunction,
) -> tuple[np.ndarray, tuple[Any, ...], np.ndarray]:
    """Return a training ND archive with coverage rows kept aligned."""

    solutions = _coerce_solution_matrix(solutions)
    unique_solutions, unique_coverages, _ = _stable_unique_rule_sets(
        solutions, coverages
    )
    if len(unique_solutions) == 0:
        return unique_solutions, tuple(), np.zeros(0, dtype=bool)

    _, raw_mask = pareto_fn(unique_solutions)
    representative_mask = np.asarray(raw_mask, dtype=bool).reshape(-1)
    if len(representative_mask) != len(unique_solutions):
        raise ValueError("pareto_solutions returned a misaligned mask")

    # The low-level Pareto primitive returns one stable representative for an
    # exact objective coordinate.  For search and validation checkpointing,
    # however, different
    # rule sets at the same nondominated coordinate can have different
    # instance-level coverage.  Recover every rule-vector-distinct solution
    # whose coordinate is one of the nondominated coordinates.
    nondominated_coordinates = {
        tuple(float(value) for value in point)
        for point in unique_solutions[representative_mask, -2:]
    }
    mask = np.asarray(
        [
            tuple(float(value) for value in point) in nondominated_coordinates
            for point in unique_solutions[:, -2:]
        ],
        dtype=bool,
    )
    archive = np.asarray(unique_solutions[mask], dtype=float)
    archive_coverages = tuple(
        coverage for coverage, keep in zip(unique_coverages, mask) if keep
    )
    return archive, archive_coverages, mask


def _stack_solutions(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if left.shape[1] != right.shape[1]:
        raise ValueError("solution matrices must have the same width")
    if len(left) == 0:
        return np.array(right, copy=True)
    if len(right) == 0:
        return np.array(left, copy=True)
    return np.vstack([left, right])


def _validation_hv(
    archive_solutions: np.ndarray,
    archive_coverages: Sequence[Any],
    valid_pos_indices: Any,
) -> float:
    """Evaluate the training archive with its aligned validation coverage."""

    if len(archive_solutions) != len(archive_coverages):
        raise ValueError("archive solutions and coverages must align")
    if len(archive_solutions) == 0:
        return 0.0
    validation_points = np.asarray(
        [
            objective_from_coverage(coverage[1], valid_pos_indices)
            for coverage in archive_coverages
        ],
        dtype=float,
    )
    return float(hypervolume_2d(nondominated_points(validation_points)))


def _validation_nondominated_aligned(
    solutions: np.ndarray,
    coverages: Sequence[Any],
    valid_pos_indices: Any,
    pareto_fn: ParetoFunction,
    *,
    validation_points: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, tuple[Any, ...], np.ndarray]:
    """Filter by validation objectives while retaining train-objective rows."""

    solutions = _coerce_solution_matrix(solutions)
    coverages = tuple(coverages)
    if len(solutions) != len(coverages):
        raise ValueError("solutions and coverages must align")
    if validation_points is None:
        points = np.asarray(
            [
                objective_from_coverage(coverage[1], valid_pos_indices)
                for coverage in coverages
            ],
            dtype=float,
        ).reshape((-1, 2))
    else:
        points = np.asarray(validation_points, dtype=float)
        if points.shape != (len(solutions), 2):
            raise ValueError("validation_points must align with solutions")
        if not np.all(np.isfinite(points)):
            raise ValueError("validation_points must contain only finite values")

    unique_solutions, unique_coverages, unique_indices = _stable_unique_rule_sets(
        solutions, coverages
    )
    if len(unique_solutions) == 0:
        return unique_solutions, tuple(), np.empty((0, 2), dtype=float)
    unique_points = np.asarray(points[list(unique_indices)], dtype=float)
    validation_proxy = np.asarray(unique_solutions, dtype=float).copy()
    validation_proxy[:, -2:] = unique_points
    _, _, mask = _nondominated_aligned(
        validation_proxy, unique_coverages, pareto_fn
    )
    archive = np.asarray(unique_solutions[mask], dtype=float)
    archive_coverages = tuple(
        coverage for coverage, keep in zip(unique_coverages, mask) if keep
    )
    return archive, archive_coverages, np.asarray(unique_points[mask], dtype=float)


def _validation_grid_aligned(
    solutions: np.ndarray,
    coverages: Sequence[Any],
    valid_pos_indices: Any,
    *,
    bins: int,
    per_bin: int,
    validation_points: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, tuple[Any, ...], np.ndarray]:
    """Build a bounded validation-stratified reporting archive.

    Recall and precision are each partitioned into equal-width bins over
    ``[0, 1]``.  Every recall bin retains the ``per_bin`` rows with highest
    validation precision; symmetrically, every precision bin retains the rows
    with highest validation recall.  Exact score ties are resolved by the
    binary rule vector, so membership and order do not depend on arrival order.

    The returned solution rows retain their original training objectives.
    Validation objectives are used only for reporting-archive membership.
    """

    solutions = _coerce_solution_matrix(solutions)
    coverages = tuple(coverages)
    if len(solutions) != len(coverages):
        raise ValueError("solutions and coverages must align")
    if bins <= 0 or per_bin <= 0:
        raise ValueError("bins and per_bin must be positive")
    if validation_points is None:
        points = np.asarray(
            [
                objective_from_coverage(coverage[1], valid_pos_indices)
                for coverage in coverages
            ],
            dtype=float,
        ).reshape((-1, 2))
    else:
        points = np.asarray(validation_points, dtype=float)
        if points.shape != (len(solutions), 2):
            raise ValueError("validation_points must align with solutions")
        if not np.all(np.isfinite(points)):
            raise ValueError("validation_points must contain only finite values")

    unique_solutions, unique_coverages, unique_indices = _stable_unique_rule_sets(
        solutions, coverages
    )
    if len(unique_solutions) == 0:
        return unique_solutions, tuple(), np.empty((0, 2), dtype=float)
    unique_points = np.asarray(points[list(unique_indices)], dtype=float)

    def bin_ids(values: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(values, dtype=float), 0.0, 1.0)
        return np.minimum(
            np.floor(clipped * bins).astype(int), bins - 1
        )

    precision_bins = bin_ids(unique_points[:, 0])
    recall_bins = bin_ids(unique_points[:, 1])
    selected_indices: list[int] = []
    selected_keys: set[bytes] = set()

    def retain(group_indices: np.ndarray, score_column: int) -> None:
        ranked = sorted(
            (int(index) for index in group_indices),
            key=lambda index: (
                -float(unique_points[index, score_column]),
                _rule_vector_key(unique_solutions[index]),
            ),
        )
        for index in ranked[:per_bin]:
            key = _rule_vector_key(unique_solutions[index])
            if key not in selected_keys:
                selected_keys.add(key)
                selected_indices.append(index)

    # First stratify by recall and maximize precision within each stratum.
    for bin_index in range(bins):
        retain(np.flatnonzero(recall_bins == bin_index), score_column=0)
    # Then stratify by precision and maximize recall within each stratum.
    for bin_index in range(bins):
        retain(np.flatnonzero(precision_bins == bin_index), score_column=1)

    selected = np.asarray(selected_indices, dtype=int)
    archive = np.asarray(unique_solutions[selected], dtype=float)
    archive_coverages = tuple(unique_coverages[index] for index in selected)
    archive_points = np.asarray(unique_points[selected], dtype=float)
    if len(archive) > 2 * bins * per_bin:
        raise RuntimeError("validation grid archive exceeded its capacity bound")
    return archive, archive_coverages, archive_points


def _copy_coverage_value(value: Any) -> Any:
    if isinstance(value, tuple):
        return tuple(_copy_coverage_value(item) for item in value)
    if isinstance(value, list):
        return tuple(_copy_coverage_value(item) for item in value)
    if hasattr(value, "copy"):
        return value.copy()
    return value


def _readonly_archive_copy(
    solutions: np.ndarray, coverages: Sequence[Any]
) -> tuple[np.ndarray, tuple[Any, ...]]:
    copied_solutions = np.array(solutions, dtype=float, copy=True)
    copied_solutions.setflags(write=False)
    copied_coverages = tuple(
        _copy_coverage_value(coverage) for coverage in coverages
    )
    return copied_solutions, copied_coverages


def _mean_candidate_overlap(
    coverages: Sequence[Any],
    *,
    max_pairs: int = 50_000,
    seed: int = 0,
) -> float:
    if len(coverages) < 2:
        return 0.0
    n = len(coverages)
    total_pairs = n * (n - 1) // 2
    if total_pairs <= max_pairs:
        pairs = (
            (left, right)
            for left in range(n)
            for right in range(left + 1, n)
        )
    else:
        # Sampling ordered distinct pairs with replacement is equivalent to
        # uniform sampling over unordered pairs for this symmetric statistic.
        rng = np.random.default_rng(seed)
        left = rng.integers(0, n, size=max_pairs)
        offsets = rng.integers(1, n, size=max_pairs)
        right = (left + offsets) % n
        pairs = zip(left.tolist(), right.tolist())
    values = [
        jaccard_similarity(coverages[left][0], coverages[right][0])
        for left, right in pairs
    ]
    return float(np.mean(values)) if values else 0.0


def _normalize_scalarizations(
    values: Optional[Sequence[Sequence[float]]],
) -> Tuple[Tuple[float, float], ...]:
    raw = DEFAULT_RULE_PROPOSAL_SCALARIZATIONS if values is None else values
    normalized = []
    for position, weights in enumerate(raw):
        array = np.asarray(weights, dtype=float)
        if array.shape != (2,) or not np.all(np.isfinite(array)):
            raise ValueError(
                f"proposal scalarization {position} must contain two finite weights"
            )
        if np.any(array < 0.0) or float(np.sum(array)) <= EPS:
            raise ValueError(
                "proposal scalarization weights must be non-negative and not all zero"
            )
        array = array / float(np.sum(array))
        normalized.append((float(array[0]), float(array[1])))
    if not normalized:
        raise ValueError("at least one proposal scalarization is required")
    return tuple(normalized)


def _even_parent_allocations(
    capacities: Sequence[int], budget: int
) -> Tuple[int, ...]:
    """Allocate an integer budget as evenly as capacities permit."""

    if budget < 0:
        raise ValueError("budget must be non-negative")
    capacities = tuple(int(value) for value in capacities)
    if any(value < 0 for value in capacities):
        raise ValueError("parent capacities must be non-negative")
    if not capacities:
        return tuple()
    target = min(int(budget), sum(capacities))
    quotient, remainder = divmod(target, len(capacities))
    allocations = [
        min(capacity, quotient + (1 if index < remainder else 0))
        for index, capacity in enumerate(capacities)
    ]
    unallocated = target - sum(allocations)
    while unallocated:
        progressed = False
        for index, capacity in enumerate(capacities):
            if allocations[index] < capacity:
                allocations[index] += 1
                unallocated -= 1
                progressed = True
                if unallocated == 0:
                    break
        if not progressed:
            raise RuntimeError("failed to distribute the proposal budget")
    return tuple(allocations)


def _coverage_union(coverages: Sequence[Any]) -> Optional[Any]:
    if not coverages:
        return None
    first = coverages[0]
    union = first.copy() if hasattr(first, "copy") else set(first)
    for coverage in coverages[1:]:
        union = union | coverage
    return union


def _coverage_novelty(coverage: Any, reference_union: Optional[Any]) -> float:
    """Label-independent fraction of rule coverage outside a reference union."""

    size = len(coverage)
    if size == 0:
        return 0.0
    if reference_union is None:
        return 1.0
    if hasattr(coverage, "intersection_cardinality"):
        overlap = int(coverage.intersection_cardinality(reference_union))
    else:
        overlap = len(set(coverage).intersection(set(reference_union)))
    return float(np.clip((size - overlap) / size, 0.0, 1.0))


class InTimeRSSearchAdapter:
    """Bind rule-set expansion/evaluation to the contextual search loop."""

    def __init__(
        self,
        singleton_solutions: np.ndarray,
        rule_coverage_list: Sequence[Any],
        train_pos_indices: Any,
        valid_pos_indices: Any,
        *,
        max_round: int = 50,
        n_process: int = 1,
        search_primitives: Optional[SearchPrimitives] = None,
        max_evaluations: Optional[int] = None,
        max_ruleset_size: Optional[int] = None,
        candidate_overlap_max_pairs: int = 50_000,
        candidate_overlap_seed: int = 0,
        context_remaining_hv_floor: float = REMAINING_HV_FLOOR,
        round_proposal_limit: Optional[int] = None,
        proposal_quality_fraction: float = 0.80,
        proposal_diversity_fraction: float = 0.20,
        proposal_scalarizations: Optional[Sequence[Sequence[float]]] = None,
        track_validation_archive: bool = False,
        track_validation_grid_archive: bool = False,
        validation_grid_bins: int = 100,
        validation_grid_per_bin: int = 3,
        front_recorder: Optional["FrontEvolutionRecorder"] = None,
    ) -> None:
        if max_round <= 0:
            raise ValueError("max_round must be positive")
        if n_process <= 0:
            raise ValueError("n_process must be positive")
        if max_evaluations is not None and max_evaluations <= 0:
            raise ValueError("max_evaluations must be positive when set")
        if max_ruleset_size is not None and max_ruleset_size <= 0:
            raise ValueError("max_ruleset_size must be positive when set")
        if candidate_overlap_max_pairs <= 0:
            raise ValueError("candidate_overlap_max_pairs must be positive")
        if not isinstance(candidate_overlap_seed, (int, np.integer)):
            raise ValueError("candidate_overlap_seed must be an integer")
        if not 0.0 < float(context_remaining_hv_floor) <= 1.0:
            raise ValueError("context_remaining_hv_floor must be in (0, 1]")
        if round_proposal_limit is not None and (
            isinstance(round_proposal_limit, bool)
            or not isinstance(round_proposal_limit, (int, np.integer))
            or round_proposal_limit <= 0
        ):
            raise ValueError("round_proposal_limit must be a positive integer when set")
        if not isinstance(track_validation_archive, (bool, np.bool_)):
            raise ValueError("track_validation_archive must be a boolean")
        if not isinstance(track_validation_grid_archive, (bool, np.bool_)):
            raise ValueError("track_validation_grid_archive must be a boolean")
        if (
            isinstance(validation_grid_bins, (bool, np.bool_))
            or not isinstance(validation_grid_bins, (int, np.integer))
            or validation_grid_bins <= 0
        ):
            raise ValueError("validation_grid_bins must be a positive integer")
        if (
            isinstance(validation_grid_per_bin, (bool, np.bool_))
            or not isinstance(validation_grid_per_bin, (int, np.integer))
            or validation_grid_per_bin <= 0
        ):
            raise ValueError(
                "validation_grid_per_bin must be a positive integer"
            )
        proposal_fractions = np.asarray(
            [proposal_quality_fraction, proposal_diversity_fraction], dtype=float
        )
        if (
            not np.all(np.isfinite(proposal_fractions))
            or np.any(proposal_fractions < 0.0)
            or not np.isclose(
                float(np.sum(proposal_fractions)), 1.0, rtol=0.0, atol=1e-12
            )
        ):
            raise ValueError(
                "proposal quality/diversity fractions must be non-negative and sum to 1"
            )

        self.rule_coverage_list = tuple(rule_coverage_list)
        if not self.rule_coverage_list:
            raise ValueError("rule_coverage_list must not be empty")
        self.n_rules = len(self.rule_coverage_list)
        self.n_columns = self.n_rules + 2
        self.singleton_solutions = _coerce_solution_matrix(
            singleton_solutions, columns=self.n_columns
        )
        if len(self.singleton_solutions) != len(self.rule_coverage_list):
            raise ValueError(
                "singleton_solutions and rule_coverage_list must have equal length"
            )
        binary = self.singleton_solutions[:, :-2]
        if not np.all((binary == 0.0) | (binary == 1.0)):
            raise ValueError("rule-selection vectors must be binary")
        if not np.all(np.sum(binary, axis=1) == 1):
            raise ValueError("singleton_solutions must select exactly one rule per row")
        if max_ruleset_size is not None and max_round > max_ruleset_size - 1:
            raise ValueError(
                "max_round cannot exceed max_ruleset_size - 1 after singleton "
                "initialization"
            )

        self.train_pos_indices = train_pos_indices
        self.valid_pos_indices = valid_pos_indices
        self.max_round = int(max_round)
        self.n_process = int(n_process)
        self.max_evaluations = (
            None
            if max_evaluations is None
            else int(max_evaluations)
        )
        self.max_ruleset_size = (
            None if max_ruleset_size is None else int(max_ruleset_size)
        )
        self.candidate_overlap_max_pairs = int(candidate_overlap_max_pairs)
        self.candidate_overlap_seed = int(candidate_overlap_seed)
        self.context_remaining_hv_floor = float(context_remaining_hv_floor)
        self.round_proposal_limit = (
            None if round_proposal_limit is None else int(round_proposal_limit)
        )
        self.proposal_quality_fraction = float(proposal_quality_fraction)
        self.proposal_diversity_fraction = float(proposal_diversity_fraction)
        self.proposal_scalarizations = _normalize_scalarizations(
            proposal_scalarizations
        )
        self.track_validation_archive = bool(track_validation_archive)
        self.track_validation_grid_archive = bool(
            track_validation_grid_archive
        )
        self.validation_grid_bins = int(validation_grid_bins)
        self.validation_grid_per_bin = int(validation_grid_per_bin)
        self.front_recorder = front_recorder
        self.primitives = search_primitives or load_search_primitives()
        # ``run`` replaces this with the actions exposed by the controller.
        # Keeping the submission default here also makes direct unit-level
        # calls to ``expand`` and ``allowed_actions`` backward compatible.
        self._active_expansion_actions = EXPANSION_ACTIONS

        # These singleton objectives are available at initialization and are
        # the only label-dependent quantities used by the optional rule
        # proposer.  No unproposed child objective is evaluated.
        self._singleton_train_points = np.asarray(
            self.singleton_solutions[:, -2:], dtype=float
        )
        self._singleton_valid_points = np.asarray(
            [
                objective_from_coverage(coverage[1], self.valid_pos_indices)
                for coverage in self.rule_coverage_list
            ],
            dtype=float,
        )
        self._singleton_proposal_quality_points = 0.5 * (
            self._singleton_train_points + self._singleton_valid_points
        )
        self._proposal_quality_scores = np.asarray(
            [
                self._singleton_proposal_quality_points @ weights
                for weights in self.proposal_scalarizations
            ],
            dtype=float,
        )
        self._proposal_quality_orders = tuple(
            tuple(
                int(index)
                for index in np.argsort(-scores, kind="stable").tolist()
            )
            for scores in self._proposal_quality_scores
        )
        self._proposal_max_quality_scores = np.max(
            self._proposal_quality_scores, axis=0
        )

        self._initial_state = self._build_initial_state()
        self._validation_archive_solutions = _empty_solutions(self.n_columns)
        self._validation_archive_coverages: tuple[Any, ...] = tuple()
        self._validation_archive_points = np.empty((0, 2), dtype=float)
        if self.track_validation_archive:
            (
                self._validation_archive_solutions,
                self._validation_archive_coverages,
                self._validation_archive_points,
            ) = _validation_nondominated_aligned(
                self.singleton_solutions,
                self.rule_coverage_list,
                self.valid_pos_indices,
                self.primitives.pareto_solutions,
                validation_points=self._singleton_valid_points,
            )
        self._validation_grid_archive_solutions = _empty_solutions(
            self.n_columns
        )
        self._validation_grid_archive_coverages: tuple[Any, ...] = tuple()
        self._validation_grid_archive_points = np.empty((0, 2), dtype=float)
        if self.track_validation_grid_archive:
            (
                self._validation_grid_archive_solutions,
                self._validation_grid_archive_coverages,
                self._validation_grid_archive_points,
            ) = _validation_grid_aligned(
                self.singleton_solutions,
                self.rule_coverage_list,
                self.valid_pos_indices,
                bins=self.validation_grid_bins,
                per_bin=self.validation_grid_per_bin,
                validation_points=self._singleton_valid_points,
            )
        if self.front_recorder is not None:
            # Record raw singleton evaluations in their proposal order.  This
            # observer is deliberately downstream of successful state
            # construction but upstream of any paper artifact export; it does
            # not feed the search archive, selector, controller, or stopper.
            self.front_recorder.record_batch(
                self.singleton_solutions,
                self.rule_coverage_list,
                native_event_index=0,
                native_event_type="initialization",
                phase="initialization",
            )

    def _build_initial_state(self) -> SearchState:
        # Do not objective-filter the expansion candidates.  Only the output
        # archive is filtered; this separation is central to the method.
        candidates, candidate_coverages, _ = _stable_unique_rule_sets(
            self.singleton_solutions, self.rule_coverage_list
        )
        empty_reference = _empty_solutions(self.n_columns)
        archive, archive_coverages, _ = _nondominated_aligned(
            candidates, candidate_coverages, self.primitives.pareto_solutions
        )
        train_hv = float(hypervolume_2d(archive[:, -2:]))
        valid_hv = _validation_hv(
            archive, archive_coverages, self.valid_pos_indices
        )
        hvc_values = safe_hvc_batch_2d(candidates[:, -2:], empty_reference)
        max_hvc = float(np.max(hvc_values)) if len(hvc_values) else 0.0
        hvc_ratio = 1.0 if max_hvc > EPS else 0.0
        return SearchState(
            round_index=0,
            candidate_solutions=candidates,
            candidate_coverages=candidate_coverages,
            front_solutions=empty_reference,
            front_coverages=tuple(),
            train_hv=train_hv,
            valid_hv=valid_hv,
            metrics={
                "max_hvc": float(max_hvc),
                "hvc_ratio": float(hvc_ratio),
                "initial_max_hvc": 0.0,
                "ratio_drop": 0.0,
                "previous_valid_gain": 0.0,
                "front_growth": 0.0,
            },
        )

    @property
    def initial_state(self) -> SearchState:
        """Return an independent copy of the initial search state."""

        state = self._initial_state
        return SearchState(
            round_index=state.round_index,
            candidate_solutions=state.candidate_solutions,
            candidate_coverages=state.candidate_coverages,
            front_solutions=state.front_solutions,
            front_coverages=state.front_coverages,
            train_hv=state.train_hv,
            valid_hv=state.valid_hv,
            metrics=state.metrics,
        )

    def reconstruct_output_archive(
        self, state: SearchState
    ) -> tuple[np.ndarray, tuple[Any, ...]]:
        """Reconstruct ``ND(reference archive union candidate pool)``."""

        merged = _stack_solutions(
            state.front_solutions, state.candidate_solutions
        )
        coverages = tuple(state.front_coverages) + tuple(state.candidate_coverages)
        archive, archive_coverages, _ = _nondominated_aligned(
            merged, coverages, self.primitives.pareto_solutions
        )
        return archive, archive_coverages

    @property
    def validation_archive(self) -> tuple[np.ndarray, tuple[Any, ...]]:
        """Return a read-only snapshot of the optional validation archive."""

        solutions, coverages = self.reconstruct_validation_archive()
        solutions.setflags(write=False)
        return solutions, coverages

    def reconstruct_validation_archive(
        self,
    ) -> tuple[np.ndarray, tuple[Any, ...]]:
        """Return an independent snapshot of the persistent validation archive.

        When validation-archive tracking is disabled, the snapshot is empty.
        Stored rows retain their original training objectives; validation
        coverage is used only to decide archive membership.
        """

        solutions, coverages = _readonly_archive_copy(
            self._validation_archive_solutions,
            self._validation_archive_coverages,
        )
        solutions.setflags(write=True)
        return solutions, coverages

    @property
    def validation_grid_archive(self) -> tuple[np.ndarray, tuple[Any, ...]]:
        """Return a read-only snapshot of the validation grid archive."""

        solutions, coverages = self.reconstruct_validation_grid_archive()
        solutions.setflags(write=False)
        return solutions, coverages

    def reconstruct_validation_grid_archive(
        self,
    ) -> tuple[np.ndarray, tuple[Any, ...]]:
        """Return an independent snapshot of the reporting-only grid archive.

        When grid tracking is disabled, the result is empty.  Rows retain
        training objectives and aligned train/validation coverage; validation
        objectives determine only bounded grid membership.
        """

        solutions, coverages = _readonly_archive_copy(
            self._validation_grid_archive_solutions,
            self._validation_grid_archive_coverages,
        )
        solutions.setflags(write=True)
        return solutions, coverages

    def reconstruct_reporting_union(
        self,
        state: SearchState,
        *,
        include_validation_grid: bool = False,
    ) -> tuple[np.ndarray, tuple[Any, ...]]:
        """Union a state's train archive with the persistent validation archive.

        Rule-vector duplicates are removed stably with the state's training
        output archive taking precedence.  This reporting-only union is not
        written back to the search state or either archive.  The bounded
        validation grid is appended only when ``include_validation_grid`` is
        true, preserving the pre-grid default behavior.
        """

        if not isinstance(include_validation_grid, (bool, np.bool_)):
            raise ValueError("include_validation_grid must be a boolean")

        train_archive, train_coverages = self.reconstruct_output_archive(state)
        merged = _stack_solutions(
            train_archive, self._validation_archive_solutions
        )
        merged_coverages = (
            tuple(train_coverages) + self._validation_archive_coverages
        )
        if include_validation_grid:
            merged = _stack_solutions(
                merged, self._validation_grid_archive_solutions
            )
            merged_coverages = (
                merged_coverages + self._validation_grid_archive_coverages
            )
        union, union_coverages, _ = _stable_unique_rule_sets(
            merged, merged_coverages
        )
        copied_union, copied_coverages = _readonly_archive_copy(
            union, union_coverages
        )
        copied_union.setflags(write=True)
        return copied_union, copied_coverages

    def _update_validation_archive(
        self,
        children: np.ndarray,
        child_coverages: Sequence[Any],
    ) -> None:
        if not self.track_validation_archive or len(children) == 0:
            return
        child_points = np.asarray(
            [
                objective_from_coverage(coverage[1], self.valid_pos_indices)
                for coverage in child_coverages
            ],
            dtype=float,
        )
        merged = _stack_solutions(
            self._validation_archive_solutions, children
        )
        merged_coverages = (
            self._validation_archive_coverages + tuple(child_coverages)
        )
        merged_points = np.vstack(
            [self._validation_archive_points, child_points]
        )
        (
            self._validation_archive_solutions,
            self._validation_archive_coverages,
            self._validation_archive_points,
        ) = _validation_nondominated_aligned(
            merged,
            merged_coverages,
            self.valid_pos_indices,
            self.primitives.pareto_solutions,
            validation_points=merged_points,
        )

    def _update_validation_grid_archive(
        self,
        children: np.ndarray,
        child_coverages: Sequence[Any],
    ) -> None:
        if not self.track_validation_grid_archive or len(children) == 0:
            return
        child_points = np.asarray(
            [
                objective_from_coverage(coverage[1], self.valid_pos_indices)
                for coverage in child_coverages
            ],
            dtype=float,
        )
        merged = _stack_solutions(
            self._validation_grid_archive_solutions, children
        )
        merged_coverages = (
            self._validation_grid_archive_coverages + tuple(child_coverages)
        )
        merged_points = np.vstack(
            [self._validation_grid_archive_points, child_points]
        )
        (
            self._validation_grid_archive_solutions,
            self._validation_grid_archive_coverages,
            self._validation_grid_archive_points,
        ) = _validation_grid_aligned(
            merged,
            merged_coverages,
            self.valid_pos_indices,
            bins=self.validation_grid_bins,
            per_bin=self.validation_grid_per_bin,
            validation_points=merged_points,
        )

    def context(
        self,
        state: SearchState,
        transitions: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        """Construct the bounded seven-dimensional controller context.

        Raw features are clipped to ``[-1, 1]`` (non-negative quantities to
        ``[0, 1]``) and divided by ``sqrt(7)``.  Therefore every coordinate is
        bounded by ``1/sqrt(7)`` and the vector norm is at most one.
        """

        del transitions  # State metrics contain the immediately previous gain.
        hvc_ratio = float(np.clip(state.metrics.get("hvc_ratio", 0.0), 0.0, 1.0))
        ratio_drop = float(
            np.clip(state.metrics.get("ratio_drop", 0.0), 0.0, 1.0)
        )
        if abs(float(state.train_hv)) <= EPS:
            relative_gap = 0.0
        else:
            relative_gap = float(
                np.clip(
                    (float(state.train_hv) - float(state.valid_hv))
                    / max(float(state.train_hv), EPS),
                    0.0,
                    1.0,
                )
            )
        previous_valid_gain = float(
            state.metrics.get("previous_valid_gain", 0.0)
        )
        previous_valid_hv = float(state.valid_hv) - previous_valid_gain
        scaled_valid_gain = float(
            np.clip(
                previous_valid_gain
                / max(1.0 - previous_valid_hv, self.context_remaining_hv_floor),
                # The floor prevents near-unit validation HV from amplifying
                # tiny fold-level noise into a saturated context feature.
                -1.0,
                1.0,
            )
        )
        candidate_overlap = float(
            np.clip(
                _mean_candidate_overlap(
                    state.candidate_coverages,
                    max_pairs=self.candidate_overlap_max_pairs,
                    seed=self.candidate_overlap_seed,
                ),
                0.0,
                1.0,
            )
        )
        round_fraction = float(
            np.clip(state.round_index / self.max_round, 0.0, 1.0)
        )
        front_growth = float(
            np.clip(state.metrics.get("front_growth", 0.0), -1.0, 1.0)
        )
        raw = np.asarray(
            [
                hvc_ratio,
                ratio_drop,
                relative_gap,
                scaled_valid_gain,
                candidate_overlap,
                round_fraction,
                front_growth,
            ],
            dtype=float,
        )
        return raw / np.sqrt(CONTEXT_DIM)

    def _propose_rules_for_parent(
        self,
        parent_solution: np.ndarray,
        parent_coverage: Any,
        allocation: int,
        *,
        quality_quota: Optional[int] = None,
    ) -> tuple[Tuple[int, ...], Mapping[str, Any]]:
        """Choose add-only rule indices without evaluating child objectives."""

        available = [
            int(index)
            for index in np.flatnonzero(parent_solution[:-2] <= 0.5)
        ]
        target = min(int(allocation), len(available))
        if target == 0:
            return tuple(), {
                "allocation": int(allocation),
                "available_rule_count": len(available),
                "quality_quota": 0,
                "diversity_quota": 0,
                "proposals": [],
            }

        if quality_quota is None:
            quality_quota = int(
                math.floor(target * self.proposal_quality_fraction + 0.5)
            )
        quality_quota = min(target, max(0, int(quality_quota)))
        diversity_quota = target - quality_quota
        selected: list[int] = []
        remaining = set(available)
        proposal_rows: list[Mapping[str, Any]] = []

        reference_union = (
            parent_coverage[0].copy()
            if hasattr(parent_coverage[0], "copy")
            else set(parent_coverage[0])
        )

        def novelty(rule_index: int) -> float:
            return _coverage_novelty(
                self.rule_coverage_list[rule_index][0],
                reference_union,
            )

        def commit(rule_index: int) -> None:
            nonlocal reference_union
            selected.append(rule_index)
            remaining.remove(rule_index)
            reference_union = (
                reference_union | self.rule_coverage_list[rule_index][0]
            )

        for quality_position in range(quality_quota):
            scalarization_index = (
                quality_position % len(self.proposal_scalarizations)
            )
            weights = self.proposal_scalarizations[scalarization_index]
            rule_index = next(
                index
                for index in self._proposal_quality_orders[scalarization_index]
                if index in remaining
            )
            chosen = {
                "rule_index": int(rule_index),
                "proposal_type": "quality",
                "scalarization": [float(weights[0]), float(weights[1])],
                "quality_score": float(
                    self._proposal_quality_scores[
                        scalarization_index, rule_index
                    ]
                ),
                "coverage_novelty": novelty(rule_index),
            }
            commit(rule_index)
            proposal_rows.append(
                {
                    **chosen,
                    "singleton_train_point": self._singleton_train_points[
                        rule_index
                    ].tolist(),
                    "singleton_validation_point": self._singleton_valid_points[
                        rule_index
                    ].tolist(),
                }
            )

        for _ in range(diversity_quota):
            rows = []
            for rule_index in sorted(remaining):
                rows.append(
                    {
                        "rule_index": rule_index,
                        "proposal_type": "diversity",
                        "scalarization": None,
                        "quality_score": float(
                            self._proposal_max_quality_scores[rule_index]
                        ),
                        "coverage_novelty": novelty(rule_index),
                    }
                )
            chosen = max(
                rows,
                key=lambda row: (
                    row["coverage_novelty"],
                    row["quality_score"],
                    -row["rule_index"],
                ),
            )
            rule_index = int(chosen["rule_index"])
            commit(rule_index)
            proposal_rows.append(
                {
                    **chosen,
                    "singleton_train_point": self._singleton_train_points[
                        rule_index
                    ].tolist(),
                    "singleton_validation_point": self._singleton_valid_points[
                        rule_index
                    ].tolist(),
                }
            )

        if len(selected) != target or len(set(selected)) != target:
            raise RuntimeError("rule proposer returned an invalid proposal set")
        return tuple(selected), {
            "allocation": int(allocation),
            "available_rule_count": len(available),
            "quality_quota": int(quality_quota),
            "diversity_quota": int(diversity_quota),
            "proposals": proposal_rows,
        }

    def _generate_proposed_children(
        self,
        selected_solutions: np.ndarray,
        selected_coverages: Sequence[Any],
    ) -> tuple[np.ndarray, tuple[Any, ...], Mapping[str, Any]]:
        """Construct and evaluate only children admitted by the proposal budget."""

        if self.round_proposal_limit is None:
            raise RuntimeError("proposal generation requires round_proposal_limit")
        capacities = [
            (
                0
                if self.max_ruleset_size is not None
                and int(np.sum(solution[:-2] > 0.5)) >= self.max_ruleset_size
                else int(np.sum(solution[:-2] <= 0.5))
            )
            for solution in selected_solutions
        ]
        allocations = _even_parent_allocations(
            capacities, self.round_proposal_limit
        )
        total_allocation = sum(allocations)
        total_quality_quota = int(
            math.floor(
                total_allocation * self.proposal_quality_fraction + 0.5
            )
        )
        total_diversity_quota = total_allocation - total_quality_quota
        diversity_allocations = _even_parent_allocations(
            allocations, total_diversity_quota
        )
        quality_allocations = tuple(
            allocation - diversity_allocation
            for allocation, diversity_allocation in zip(
                allocations, diversity_allocations
            )
        )
        child_rows = []
        child_coverages = []
        parent_rows = []
        for parent_position, (
            parent,
            parent_coverage,
            allocation,
            quality_quota,
        ) in enumerate(
            zip(
                selected_solutions,
                selected_coverages,
                allocations,
                quality_allocations,
            )
        ):
            rule_indices, proposal_diagnostics = self._propose_rules_for_parent(
                parent,
                parent_coverage,
                allocation,
                quality_quota=quality_quota,
            )
            for rule_index in rule_indices:
                child = np.asarray(parent, dtype=float).copy()
                if child[rule_index] > 0.5:
                    raise RuntimeError("rule proposer violated add-only semantics")
                child[rule_index] = 1.0
                train_coverage = (
                    parent_coverage[0] | self.rule_coverage_list[rule_index][0]
                )
                valid_coverage = (
                    parent_coverage[1] | self.rule_coverage_list[rule_index][1]
                )
                child[-2:] = objective_from_coverage(
                    train_coverage, self.train_pos_indices
                )
                child_rows.append(child)
                child_coverages.append((train_coverage, valid_coverage))
            parent_rows.append(
                {
                    "parent_position": int(parent_position),
                    "parent_rule_indices": np.flatnonzero(
                        parent[:-2] > 0.5
                    ).astype(int).tolist(),
                    "allocated_proposal_limit": int(allocation),
                    "proposed_rule_indices": list(rule_indices),
                    **dict(proposal_diagnostics),
                }
            )

        generated = (
            _empty_solutions(self.n_columns)
            if not child_rows
            else np.asarray(child_rows, dtype=float)
        )
        if len(generated) > self.round_proposal_limit:
            raise RuntimeError("proposed children exceed round_proposal_limit")
        return generated, tuple(child_coverages), {
            "mode": "deterministic_singleton_quality_diversity_v1",
            "round_proposal_limit": int(self.round_proposal_limit),
            "quality_fraction": float(self.proposal_quality_fraction),
            "diversity_fraction": float(self.proposal_diversity_fraction),
            "quality_quota": int(total_quality_quota),
            "diversity_quota": int(total_diversity_quota),
            "scalarizations": [
                [float(weights[0]), float(weights[1])]
                for weights in self.proposal_scalarizations
            ],
            "parent_allocations": parent_rows,
        }

    def expand(
        self,
        selection: Any,
        state: SearchState,
        action: int,
    ) -> ExpansionResult:
        """Generate children and stably deduplicate their rule vectors.

        With ``round_proposal_limit=None`` this is exhaustive add-one
        expansion.  Otherwise the deterministic rule proposer constructs only
        the admitted add-one-rule children; unproposed child objectives are
        never evaluated.
        """

        capacity = (
            max(self._active_expansion_actions) * self.n_rules
            if self.round_proposal_limit is None
            else self.round_proposal_limit
        )
        selected_solutions = _coerce_solution_matrix(
            selection.solutions, columns=self.n_columns
        )
        selected_coverages = tuple(selection.coverages)
        if len(selected_solutions) != len(selected_coverages):
            raise ValueError("selected solutions and coverages must align")
        current_archive, _ = self.reconstruct_output_archive(state)
        archive_rule_vectors = {
            _rule_vector_key(solution) for solution in current_archive
        }
        selected_outside_archive_count = sum(
            _rule_vector_key(solution) not in archive_rule_vectors
            for solution in selected_solutions
        )

        no_available_rule = len(selected_solutions) == 0 or bool(
            np.all(
                np.sum(selected_solutions[:, :-2], axis=1)
                >= (
                    self.n_rules
                    if self.max_ruleset_size is None
                    else self.max_ruleset_size
                )
            )
        )
        if no_available_rule:
            no_child_metadata = {
                "action": int(action),
                "generated_child_count": 0,
                "unique_child_count": 0,
                "duplicate_child_count": 0,
                "observer_elapsed_seconds": 0.0,
                "selected_outside_output_archive_count": int(
                    selected_outside_archive_count
                ),
                "proposal_mode": self.round_proposal_limit is not None,
            }
            if self.round_proposal_limit is not None:
                no_child_metadata["rule_proposal"] = {
                    "mode": "deterministic_singleton_quality_diversity_v1",
                    "round_proposal_limit": int(self.round_proposal_limit),
                    "quality_fraction": float(self.proposal_quality_fraction),
                    "diversity_fraction": float(self.proposal_diversity_fraction),
                    "quality_quota": 0,
                    "diversity_quota": 0,
                    "scalarizations": [
                        [float(weights[0]), float(weights[1])]
                        for weights in self.proposal_scalarizations
                    ],
                    "parent_allocations": [],
                }
            return ExpansionResult(
                solutions=_empty_solutions(self.n_columns),
                coverages=tuple(),
                unique_evaluations=0,
                normalization_capacity=capacity,
                metadata=no_child_metadata,
            )

        proposal_metadata: Optional[Mapping[str, Any]] = None
        if self.round_proposal_limit is None:
            generated_solutions, generated_coverages = self.primitives.gen_next_solutions(
                selected_solutions,
                list(self.rule_coverage_list),
                list(selected_coverages),
                self.train_pos_indices,
                self.n_process,
            )
        else:
            (
                generated_solutions,
                generated_coverages,
                proposal_metadata,
            ) = self._generate_proposed_children(
                selected_solutions, selected_coverages
            )
        generated_solutions = _coerce_solution_matrix(
            generated_solutions, columns=self.n_columns
        )
        generated_coverages = tuple(generated_coverages)
        if len(generated_solutions) != len(generated_coverages):
            raise ValueError("child generation returned misaligned coverages")
        if self.max_ruleset_size is not None and len(generated_solutions):
            generated_cardinalities = np.sum(
                generated_solutions[:, :-2] > 0.5, axis=1
            )
            if np.any(generated_cardinalities > self.max_ruleset_size):
                raise RuntimeError(
                    "generated child exceeds the frozen max_ruleset_size"
                )
        observer_elapsed_seconds = 0.0
        if self.front_recorder is not None:
            # Ingest before stable deduplication.  Every raw child has already
            # had its train objective computed by the active generation path
            # and therefore counts as a paired evaluation under the paper
            # ledger, even if an equal rule vector appears earlier in the same
            # batch.
            observer_before = float(
                getattr(self.front_recorder, "observer_recording_time_s", 0.0)
            )
            self.front_recorder.record_batch(
                generated_solutions,
                generated_coverages,
                native_event_index=int(state.round_index) + 1,
                native_event_type="expansion_round",
                phase="child",
            )
            observer_elapsed_seconds = max(
                0.0,
                float(
                    getattr(
                        self.front_recorder,
                        "observer_recording_time_s",
                        observer_before,
                    )
                )
                - observer_before,
            )
        unique_solutions, unique_coverages, _ = _stable_unique_rule_sets(
            generated_solutions, generated_coverages
        )
        generated_count = len(generated_solutions)
        unique_count = len(unique_solutions)
        metadata = {
            "action": int(action),
            "generated_child_count": int(generated_count),
            "unique_child_count": int(unique_count),
            "duplicate_child_count": int(generated_count - unique_count),
            "observer_elapsed_seconds": float(observer_elapsed_seconds),
            "selected_outside_output_archive_count": int(
                selected_outside_archive_count
            ),
            "proposal_mode": self.round_proposal_limit is not None,
        }
        if proposal_metadata is not None:
            metadata["rule_proposal"] = dict(proposal_metadata)
        return ExpansionResult(
            solutions=unique_solutions,
            coverages=unique_coverages,
            unique_evaluations=unique_count,
            normalization_capacity=capacity,
            metadata=metadata,
        )

    @staticmethod
    def _consumed_number_of_evaluations(
        transitions: Sequence[Mapping[str, Any]],
    ) -> int:
        return int(
            sum(
                int(transition["expansion"].get("number_of_evaluations", 0))
                for transition in transitions
            )
        )

    def allowed_actions(
        self,
        state: SearchState,
        transitions: Sequence[Mapping[str, Any]],
    ) -> Tuple[int, ...]:
        """Mask equivalent widths and actions that would exceed a hard budget."""

        base_actions = distinct_effective_width_actions(
            state,
            transitions,
            actions=self._active_expansion_actions,
        )
        if self.max_evaluations is None:
            return base_actions

        remaining = self.max_evaluations - self._consumed_number_of_evaluations(
            transitions
        )
        if remaining <= 0:
            return tuple()
        rule_counts = np.sum(state.candidate_solutions[:, :-2] > 0.5, axis=1)
        if len(rule_counts) == 0:
            return tuple()
        # Candidate pools are layer-wise, hence normally share a rule count.
        # Using the largest missing-rule count remains a strict upper bound if
        # a custom integration supplies mixed depths.
        missing_rules = self.n_rules - rule_counts
        if self.max_ruleset_size is not None:
            # The cardinality cap limits whether a parent may be expanded;
            # it does not reduce the number of distinct one-rule additions
            # available before that cap is reached.
            missing_rules = np.where(
                rule_counts >= self.max_ruleset_size,
                0,
                missing_rules,
            )
        max_missing_rules = max(0, int(np.max(missing_rules)))
        def evaluation_upper_bound(action: int) -> int:
            exhaustive_bound = (
                min(action, len(state.candidate_solutions)) * max_missing_rules
            )
            if self.round_proposal_limit is None:
                return exhaustive_bound
            return min(self.round_proposal_limit, exhaustive_bound)

        return tuple(
            action
            for action in base_actions
            if evaluation_upper_bound(action) <= remaining
        )

    def evaluate(
        self,
        expansion: ExpansionResult,
        state: SearchState,
        action: int,
    ) -> EvaluationResult:
        """Update the output archive without filtering the next candidate pool."""

        current_archive, current_coverages = self.reconstruct_output_archive(state)
        children = _coerce_solution_matrix(
            expansion.solutions, columns=self.n_columns
        )
        child_coverages = tuple(expansion.coverages)
        if len(children) != len(child_coverages):
            raise ValueError("expanded solutions and coverages must align")

        if len(children) == 0:
            next_archive = current_archive
            next_archive_coverages = current_coverages
            terminal_reason = "no_children"
        else:
            merged = _stack_solutions(current_archive, children)
            merged_coverages = current_coverages + child_coverages
            next_archive, next_archive_coverages, _ = _nondominated_aligned(
                merged, merged_coverages, self.primitives.pareto_solutions
            )
            terminal_reason = None

        train_hv = float(hypervolume_2d(next_archive[:, -2:]))
        valid_hv = _validation_hv(
            next_archive, next_archive_coverages, self.valid_pos_indices
        )
        hvc_values = safe_hvc_batch_2d(
            children[:, -2:], current_archive[:, -2:]
        )
        max_hvc = float(np.max(hvc_values)) if len(hvc_values) else 0.0
        initial_max_hvc = float(state.metrics.get("initial_max_hvc", 0.0))
        if initial_max_hvc <= EPS and max_hvc > EPS:
            initial_max_hvc = max_hvc
        if initial_max_hvc <= EPS:
            hvc_ratio = 0.0
        else:
            hvc_ratio = float(np.clip(max_hvc / initial_max_hvc, 0.0, 1.0))
        previous_ratio = float(state.metrics.get("hvc_ratio", 0.0))
        ratio_drop = float(np.clip(previous_ratio - hvc_ratio, 0.0, 1.0))
        current_coordinate_count = len(
            np.unique(current_archive[:, -2:], axis=0)
        ) if len(current_archive) else 0
        next_coordinate_count = len(
            np.unique(next_archive[:, -2:], axis=0)
        ) if len(next_archive) else 0
        front_growth = float(
            (next_coordinate_count - current_coordinate_count)
            / max(current_coordinate_count, 1)
        )
        archive_rule_vectors = {
            _rule_vector_key(solution) for solution in next_archive
        }
        archived_child_count = sum(
            _rule_vector_key(child) in archive_rule_vectors for child in children
        )
        # This optional archive is reporting-only.  Updating it after all
        # search quantities above are fixed prevents it from influencing the
        # candidate pool, training archive, context, reward, or stopping logic.
        self._update_validation_archive(children, child_coverages)
        self._update_validation_grid_archive(children, child_coverages)

        # All unique children remain eligible at the next depth, including
        # objective-dominated and objective-tied states.  The output archive
        # remains separately nondominated.
        return EvaluationResult(
            candidate_solutions=children,
            candidate_coverages=child_coverages,
            front_solutions=current_archive,
            front_coverages=current_coverages,
            train_hv=train_hv,
            valid_hv=valid_hv,
            metrics={
                "max_hvc": float(max_hvc),
                "hvc_ratio": float(hvc_ratio),
                "initial_max_hvc": float(initial_max_hvc),
                "ratio_drop": float(ratio_drop),
                "previous_valid_gain": float(valid_hv - state.valid_hv),
                "front_growth": float(front_growth),
            },
            terminal_reason=terminal_reason,
            metadata={
                "action": int(action),
                "current_output_archive_count": len(current_archive),
                "post_output_archive_count": len(next_archive),
                "current_pareto_coordinate_count": current_coordinate_count,
                "post_pareto_coordinate_count": next_coordinate_count,
                "next_candidate_count": len(children),
                "dominated_or_tied_candidate_count": int(
                    len(children) - archived_child_count
                ),
            },
        )

    def run(
        self,
        *,
        controller: Optional[ContextualLinUCBController] = None,
        selector_fn: Optional[Callable[..., Any]] = None,
        selector_kwargs: Optional[Mapping[str, Any]] = None,
        reward_config: Optional[RewardConfig] = None,
        commitment_config: Optional[CommitmentConfig] = None,
        stopper: Optional[DeterministicStopper] = None,
        action_neighborhood_radius: Optional[int] = None,
        action_neighborhood_unrestricted_decisions: int = 0,
    ) -> SearchResult:
        """Run the atomic contextual loop with rule-set search mechanics."""

        active_controller = controller or ContextualLinUCBController(
            EXPANSION_ACTIONS, context_dim=CONTEXT_DIM
        )
        self._active_expansion_actions = validate_expansion_actions(
            active_controller.actions
        )
        active_stopper = stopper or DeterministicStopper(
            StopConfig(
                max_rounds=self.max_round,
                min_rounds=min(6, self.max_round),
                patience=4,
            )
        )

        def budget_aware_stopper(state, transitions):
            reason = active_stopper(state, transitions)
            if reason is not None:
                return reason
            if not self.allowed_actions(state, transitions):
                return "evaluation_budget"
            return None

        selector_override = (
            {} if selector_fn is None else {"selector_fn": selector_fn}
        )
        return run_contextual_search(
            self.initial_state,
            controller=active_controller,
            context_fn=self.context,
            expand_fn=self.expand,
            evaluate_fn=self.evaluate,
            valid_pos_indices=self.valid_pos_indices,
            stopper=budget_aware_stopper,
            selector_kwargs=selector_kwargs,
            reward_config=reward_config,
            allowed_actions_fn=self.allowed_actions,
            commitment_config=commitment_config,
            action_neighborhood_radius=action_neighborhood_radius,
            action_neighborhood_unrestricted_decisions=(
                action_neighborhood_unrestricted_decisions
            ),
            **selector_override,
        )


def run_intimers_search(
    singleton_solutions: np.ndarray,
    rule_coverage_list: Sequence[Any],
    train_pos_indices: Any,
    valid_pos_indices: Any,
    *,
    max_round: int = 50,
    n_process: int = 1,
    search_primitives: Optional[SearchPrimitives] = None,
    controller: Optional[ContextualLinUCBController] = None,
    selector_fn: Optional[Callable[..., Any]] = None,
    selector_kwargs: Optional[Mapping[str, Any]] = None,
    reward_config: Optional[RewardConfig] = None,
    commitment_config: Optional[CommitmentConfig] = None,
    stopper: Optional[DeterministicStopper] = None,
    max_evaluations: Optional[int] = None,
    max_ruleset_size: Optional[int] = None,
    candidate_overlap_max_pairs: int = 50_000,
    candidate_overlap_seed: int = 0,
    context_remaining_hv_floor: float = REMAINING_HV_FLOOR,
    round_proposal_limit: Optional[int] = None,
    proposal_quality_fraction: float = 0.80,
    proposal_diversity_fraction: float = 0.20,
    proposal_scalarizations: Optional[Sequence[Sequence[float]]] = None,
    track_validation_archive: bool = False,
    track_validation_grid_archive: bool = False,
    validation_grid_bins: int = 100,
    validation_grid_per_bin: int = 3,
    front_recorder: Optional["FrontEvolutionRecorder"] = None,
    action_neighborhood_radius: Optional[int] = None,
    action_neighborhood_unrestricted_decisions: int = 0,
) -> SearchResult:
    """Convenience entry point for one complete InTimeRS run."""

    adapter = InTimeRSSearchAdapter(
        singleton_solutions,
        rule_coverage_list,
        train_pos_indices,
        valid_pos_indices,
        max_round=max_round,
        n_process=n_process,
        search_primitives=search_primitives,
        max_evaluations=max_evaluations,
        max_ruleset_size=max_ruleset_size,
        candidate_overlap_max_pairs=candidate_overlap_max_pairs,
        candidate_overlap_seed=candidate_overlap_seed,
        context_remaining_hv_floor=context_remaining_hv_floor,
        round_proposal_limit=round_proposal_limit,
        proposal_quality_fraction=proposal_quality_fraction,
        proposal_diversity_fraction=proposal_diversity_fraction,
        proposal_scalarizations=proposal_scalarizations,
        track_validation_archive=track_validation_archive,
        track_validation_grid_archive=track_validation_grid_archive,
        validation_grid_bins=validation_grid_bins,
        validation_grid_per_bin=validation_grid_per_bin,
        front_recorder=front_recorder,
    )
    return adapter.run(
        controller=controller,
        selector_fn=selector_fn,
        selector_kwargs=selector_kwargs,
        reward_config=reward_config,
        commitment_config=commitment_config,
        stopper=stopper,
        action_neighborhood_radius=action_neighborhood_radius,
        action_neighborhood_unrestricted_decisions=(
            action_neighborhood_unrestricted_decisions
        ),
    )


__all__ = [
    "CONTEXT_DIM",
    "DEFAULT_RULE_PROPOSAL_SCALARIZATIONS",
    "InTimeRSSearchAdapter",
    "SearchPrimitives",
    "load_search_primitives",
    "run_intimers_search",
]
