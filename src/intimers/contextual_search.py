"""Atomic orchestration for contextual control of Pareto rule-set search.

The public loop in this module deliberately separates search mechanics from
the controller.  One transition always has the following order::

    observe -> select k -> select parents -> expand -> evaluate
            -> compute reward -> update the same (context, k) -> log

The expansion and evaluation functions are injected.  Production integration
can therefore wrap the bundled add-one and Pareto primitives, while unit tests
can use small deterministic functions.

Stopping is not a bandit action.  A deterministic stop check runs before each
transition.  An evaluation may additionally report that the just-completed
transition exhausted the search; that terminal action is still updated before
the loop exits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

try:  # Package import used by tests and ``python -m`` execution.
    from .risk_diversity_selector import (
        SelectionResult,
        jaccard_similarity,
        select_risk_diverse_parents,
    )
except ImportError:  # Script-style import used by the legacy benchmark entrypoint.
    from risk_diversity_selector import (  # type: ignore
        SelectionResult,
        jaccard_similarity,
        select_risk_diverse_parents,
    )


EXPANSION_ACTIONS: Tuple[int, ...] = (5, 10, 15)
EPS = 1e-12


def validate_expansion_actions(actions: Sequence[int]) -> Tuple[int, ...]:
    """Return a validated ordered set of positive expansion widths.

    Expansion widths are ordered control intensities rather than arbitrary
    labels.  Requiring a strictly increasing sequence makes the controller's
    fallback, warm-start order, and effective-width masking unambiguous while
    allowing experiments to extend the default ``(5, 10, 15)`` set.
    """

    raw_actions = tuple(actions)
    if not raw_actions:
        raise ValueError("controller actions must not be empty")
    if any(
        not isinstance(action, (int, np.integer)) or isinstance(action, bool)
        for action in raw_actions
    ):
        raise ValueError("controller actions must contain only integer widths")
    validated = tuple(int(action) for action in raw_actions)
    if any(action <= 0 for action in validated):
        raise ValueError("controller actions must be positive")
    if len(set(validated)) != len(validated):
        raise ValueError("controller actions must be unique")
    if any(left >= right for left, right in zip(validated, validated[1:])):
        raise ValueError("controller actions must be strictly increasing")
    return validated


class ContextualController(Protocol):
    """Minimal controller interface required by :func:`run_contextual_search`."""

    actions: Sequence[int]

    def select(
        self,
        context: Sequence[float] | np.ndarray,
        *,
        allowed_actions: Optional[Sequence[int]] = None,
    ) -> int:
        ...

    def update(
        self,
        context: Sequence[float] | np.ndarray,
        action: int,
        reward: float,
    ) -> None:
        ...


@dataclass
class SearchState:
    """All search data visible at the start of a transition.

    ``candidate_*`` contains partial rule sets eligible for selection in this
    round.  ``front_*`` is the archive immediately before those candidates
    were added and is therefore the HVC reference used by the selector.  The
    current archive is recoverable as the nondominated union of ``front_*``
    and ``candidate_*``.  ``metrics`` may hold deterministic stop signals,
    for example ``hvc_ratio``.
    """

    round_index: int
    candidate_solutions: np.ndarray
    candidate_coverages: Sequence[Any]
    front_solutions: np.ndarray
    front_coverages: Sequence[Any]
    train_hv: float
    valid_hv: float
    metrics: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.candidate_solutions = _coerce_solutions(
            self.candidate_solutions, "candidate_solutions"
        )
        self.front_solutions = _coerce_solutions(
            self.front_solutions, "front_solutions"
        )
        self.candidate_coverages = tuple(self.candidate_coverages)
        self.front_coverages = tuple(self.front_coverages)
        self.metrics = dict(self.metrics)
        if self.round_index < 0:
            raise ValueError("round_index must be non-negative")
        if len(self.candidate_solutions) != len(self.candidate_coverages):
            raise ValueError(
                "candidate_solutions and candidate_coverages must align"
            )
        if len(self.front_solutions) != len(self.front_coverages):
            raise ValueError("front_solutions and front_coverages must align")
        if not np.isfinite(self.train_hv) or not np.isfinite(self.valid_hv):
            raise ValueError("train_hv and valid_hv must be finite")
        if not 0.0 <= self.train_hv <= 1.0 or not 0.0 <= self.valid_hv <= 1.0:
            raise ValueError("train_hv and valid_hv must lie in [0, 1]")
        if not all(np.isfinite(value) for value in self.metrics.values()):
            raise ValueError("state metrics must be finite")


@dataclass(frozen=True)
class ExpansionResult:
    """Children produced from the selected partial rule sets.

    ``normalization_capacity`` is the fixed per-round denominator for the
    evaluation-cost penalty.  In the rule-set integration it should normally be
    ``max(controller.actions) * number_of_candidate_rules`` rather than an
    action-specific denominator, so wider actions retain their higher cost.
    """

    solutions: np.ndarray
    coverages: Sequence[Any]
    unique_evaluations: int
    normalization_capacity: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        solutions = _coerce_solutions(self.solutions, "expanded solutions")
        coverages = tuple(self.coverages)
        if len(solutions) != len(coverages):
            raise ValueError("expanded solutions and coverages must align")
        if self.unique_evaluations < 0:
            raise ValueError("unique_evaluations must be non-negative")
        if self.normalization_capacity < 0:
            raise ValueError("normalization_capacity must be non-negative")
        if self.normalization_capacity == 0 and self.unique_evaluations != 0:
            raise ValueError("a zero capacity cannot contain evaluations")
        if self.unique_evaluations > self.normalization_capacity:
            raise ValueError(
                "unique_evaluations cannot exceed normalization_capacity"
            )
        object.__setattr__(self, "solutions", solutions)
        object.__setattr__(self, "coverages", coverages)
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True)
class EvaluationResult:
    """Search state obtained after evaluating one expansion batch."""

    candidate_solutions: np.ndarray
    candidate_coverages: Sequence[Any]
    front_solutions: np.ndarray
    front_coverages: Sequence[Any]
    train_hv: float
    valid_hv: float
    metrics: Mapping[str, float] = field(default_factory=dict)
    terminal_reason: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        candidates = _coerce_solutions(
            self.candidate_solutions, "evaluated candidate_solutions"
        )
        front = _coerce_solutions(self.front_solutions, "evaluated front_solutions")
        candidate_coverages = tuple(self.candidate_coverages)
        front_coverages = tuple(self.front_coverages)
        if len(candidates) != len(candidate_coverages):
            raise ValueError("evaluated candidates and coverages must align")
        if len(front) != len(front_coverages):
            raise ValueError("evaluated front and coverages must align")
        if not np.isfinite(self.train_hv) or not np.isfinite(self.valid_hv):
            raise ValueError("evaluated train_hv and valid_hv must be finite")
        if not 0.0 <= self.train_hv <= 1.0 or not 0.0 <= self.valid_hv <= 1.0:
            raise ValueError("evaluated train_hv and valid_hv must lie in [0, 1]")
        metrics = dict(self.metrics)
        if not all(np.isfinite(value) for value in metrics.values()):
            raise ValueError("evaluation metrics must be finite")
        if self.terminal_reason is not None and not str(self.terminal_reason).strip():
            raise ValueError("terminal_reason must be non-empty when supplied")
        object.__setattr__(self, "candidate_solutions", candidates)
        object.__setattr__(self, "candidate_coverages", candidate_coverages)
        object.__setattr__(self, "front_solutions", front)
        object.__setattr__(self, "front_coverages", front_coverages)
        object.__setattr__(self, "metrics", metrics)
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True)
class RewardConfig:
    """Scales and weights for the auditable transition reward."""

    valid_gain_weight: float = 1.0
    gap_increase_weight: float = 0.3
    overlap_weight: float = 0.02
    overlap_threshold: float = 0.55
    evaluation_cost_weight: float = 0.05
    remaining_hv_floor: float = 0.01
    reward_clip: float = 1.0

    def __post_init__(self) -> None:
        weights = (
            self.valid_gain_weight,
            self.gap_increase_weight,
            self.overlap_weight,
            self.evaluation_cost_weight,
        )
        if any((not np.isfinite(weight) or weight < 0) for weight in weights):
            raise ValueError("reward weights must be finite and non-negative")
        if not 0.0 <= self.overlap_threshold <= 1.0:
            raise ValueError("overlap_threshold must be in [0, 1]")
        if not np.isfinite(self.reward_clip) or self.reward_clip <= 0:
            raise ValueError("reward_clip must be finite and positive")
        if not 0.0 < self.remaining_hv_floor <= 1.0:
            raise ValueError("remaining_hv_floor must be in (0, 1]")


@dataclass(frozen=True)
class CommitmentConfig:
    """Pre-registered thresholds for descriptive search-behaviour labels."""

    overlap_threshold: float = 0.55
    hvc_ratio_threshold: float = 0.10
    hv_gain_tolerance: float = 1e-4
    redundant_consecutive_rounds: int = 3

    def __post_init__(self) -> None:
        if not 0.0 <= self.overlap_threshold <= 1.0:
            raise ValueError("overlap_threshold must be in [0, 1]")
        if self.hvc_ratio_threshold < 0.0:
            raise ValueError("hvc_ratio_threshold must be non-negative")
        if self.hv_gain_tolerance < 0.0:
            raise ValueError("hv_gain_tolerance must be non-negative")
        if self.redundant_consecutive_rounds <= 0:
            raise ValueError("redundant_consecutive_rounds must be positive")


def classify_commitment_transition(
    previous_state: SearchState,
    evaluation: EvaluationResult,
    *,
    selected_overlap: float,
    previous_redundant_streak: int,
    config: Optional[CommitmentConfig] = None,
) -> Dict[str, Any]:
    """Label redundant/harmful commitment signals for offline analysis.

    These labels describe observed transitions; they do not alter the action,
    reward, archive, or stop rule.
    """

    config = config or CommitmentConfig()
    train_gain = float(evaluation.train_hv - previous_state.train_hv)
    valid_gain = float(evaluation.valid_hv - previous_state.valid_hv)
    hvc_ratio = float(evaluation.metrics.get("hvc_ratio", 1.0))
    redundant_signal = bool(
        selected_overlap >= config.overlap_threshold
        and hvc_ratio <= config.hvc_ratio_threshold
        and valid_gain <= config.hv_gain_tolerance
    )
    redundant_streak = (
        previous_redundant_streak + 1 if redundant_signal else 0
    )
    harmful_signal = bool(
        train_gain > config.hv_gain_tolerance
        and valid_gain < -config.hv_gain_tolerance
    )
    return {
        "train_hv_gain": train_gain,
        "valid_hv_gain": valid_gain,
        "hvc_ratio": hvc_ratio,
        "redundant_signal": redundant_signal,
        "redundant_streak": redundant_streak,
        "redundant_episode_active": (
            redundant_streak >= config.redundant_consecutive_rounds
        ),
        "redundant_episode_started": (
            redundant_streak == config.redundant_consecutive_rounds
        ),
        "harmful_signal": harmful_signal,
    }


@dataclass(frozen=True)
class StopConfig:
    """Independent deterministic stopping rule configuration."""

    max_rounds: int = 50
    min_rounds: int = 6
    patience: int = 4
    hvc_ratio_threshold: float = 0.03
    valid_gain_tolerance: float = 1e-4

    def __post_init__(self) -> None:
        if self.max_rounds <= 0:
            raise ValueError("max_rounds must be positive")
        if self.min_rounds < 0 or self.min_rounds > self.max_rounds:
            raise ValueError("min_rounds must be in [0, max_rounds]")
        if self.patience <= 0:
            raise ValueError("patience must be positive")
        if self.hvc_ratio_threshold < 0 or self.valid_gain_tolerance < 0:
            raise ValueError("stop thresholds must be non-negative")


class DeterministicStopper:
    """Stop on exhaustion, a hard round limit, or low-HVC stagnation.

    Low-HVC stagnation is used only when the integration supplies
    ``state.metrics['hvc_ratio']``.  It requires ``patience`` consecutive
    transitions without validation-HV gain above the configured tolerance.
    """

    def __init__(self, config: Optional[StopConfig] = None) -> None:
        self.config = config or StopConfig()

    def __call__(
        self,
        state: SearchState,
        transitions: Sequence[Mapping[str, Any]],
    ) -> Optional[str]:
        if len(state.candidate_solutions) == 0:
            return "no_expansion_candidates"
        if state.round_index >= self.config.max_rounds:
            return "max_rounds"
        if state.round_index < self.config.min_rounds:
            return None
        hvc_ratio = state.metrics.get("hvc_ratio")
        if hvc_ratio is None or hvc_ratio > self.config.hvc_ratio_threshold:
            return None
        if len(transitions) < self.config.patience:
            return None
        window_start = len(transitions) - self.config.patience
        initial_valid_hv = float(transitions[0]["pre"]["valid_hv"])
        earlier_values = [initial_valid_hv] + [
            float(transition["evaluation"]["valid_hv"])
            for transition in transitions[:window_start]
        ]
        recent_values = [
            float(transition["evaluation"]["valid_hv"])
            for transition in transitions[window_start:]
        ]
        if max(recent_values) <= max(earlier_values) + self.config.valid_gain_tolerance:
            return "low_hvc_validation_stagnation"
        return None


@dataclass(frozen=True)
class SearchResult:
    final_state: SearchState
    best_state: SearchState
    best_round: int
    transitions: Tuple[Mapping[str, Any], ...]
    stop_reason: str
    n_actions: int
    n_updates: int
    final_stop_event: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not (len(self.transitions) == self.n_actions == self.n_updates):
            raise ValueError(
                "trace invariant violated: transitions, actions, and updates differ"
            )
        if self.best_round < 0 or self.best_round > self.final_state.round_index:
            raise ValueError("best_round is outside the executed search trajectory")
        final_stop_event = dict(self.final_stop_event)
        if final_stop_event.get("event_type") != "stop":
            raise ValueError("final_stop_event must have event_type='stop'")
        if final_stop_event.get("stop_reason") != self.stop_reason:
            raise ValueError("final_stop_event stop_reason must match stop_reason")
        expected_counts = {
            "n_actions": self.n_actions,
            "n_updates": self.n_updates,
            "n_transitions": len(self.transitions),
        }
        for key, expected in expected_counts.items():
            if final_stop_event.get(key) != expected:
                raise ValueError(f"final_stop_event {key} does not match the trace")
        try:
            json.dumps(final_stop_event, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("final_stop_event must be JSON-safe") from exc
        object.__setattr__(self, "final_stop_event", final_stop_event)


ContextFunction = Callable[[SearchState, Sequence[Mapping[str, Any]]], Sequence[float]]
ExpandFunction = Callable[[SelectionResult, SearchState, int], ExpansionResult]
EvaluateFunction = Callable[[ExpansionResult, SearchState, int], EvaluationResult]
StopFunction = Callable[
    [SearchState, Sequence[Mapping[str, Any]]], Optional[str]
]
SelectorFunction = Callable[..., SelectionResult]
AllowedActionsFunction = Callable[
    [SearchState, Sequence[Mapping[str, Any]]], Sequence[int]
]


def distinct_effective_width_actions(
    state: SearchState,
    transitions: Sequence[Mapping[str, Any]],
    *,
    actions: Sequence[int] = EXPANSION_ACTIONS,
) -> Tuple[int, ...]:
    """Keep one nominal action for each distinct effective batch width."""

    del transitions
    actions = validate_expansion_actions(actions)
    candidate_count = len(state.candidate_solutions)
    allowed = []
    seen_widths = set()
    for action in actions:
        effective_width = min(action, candidate_count)
        if effective_width not in seen_widths:
            seen_widths.add(effective_width)
            allowed.append(action)
    return tuple(allowed)


def _coerce_solutions(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return np.array(array, dtype=float, copy=True)


def mean_selected_overlap(coverages: Sequence[Any]) -> float:
    """Mean pairwise Jaccard overlap of selected training coverages."""

    train_coverages = [coverage[0] for coverage in coverages]
    if len(train_coverages) < 2:
        return 0.0
    values = [
        jaccard_similarity(train_coverages[i], train_coverages[j])
        for i in range(len(train_coverages))
        for j in range(i + 1, len(train_coverages))
    ]
    return float(np.mean(values))


def compute_transition_reward(
    previous_state: SearchState,
    evaluation: EvaluationResult,
    *,
    selected_overlap: float,
    expansion: ExpansionResult,
    config: Optional[RewardConfig] = None,
) -> tuple[float, Dict[str, float]]:
    """Compute and decompose the reward for exactly one transition."""

    config = config or RewardConfig()
    if not 0.0 <= selected_overlap <= 1.0 + EPS:
        raise ValueError("selected_overlap must be in [0, 1]")

    valid_gain_raw = float(evaluation.valid_hv - previous_state.valid_hv)
    remaining_valid_hv = max(
        1.0 - float(previous_state.valid_hv), config.remaining_hv_floor
    )
    valid_gain_normalized = float(
        np.clip(valid_gain_raw / remaining_valid_hv, -1.0, 1.0)
    )
    previous_gap = max(
        0.0,
        float(previous_state.train_hv - previous_state.valid_hv)
        / max(float(previous_state.train_hv), EPS),
    )
    current_gap = max(
        0.0,
        float(evaluation.train_hv - evaluation.valid_hv)
        / max(float(evaluation.train_hv), EPS),
    )
    positive_gap_increase_raw = max(0.0, current_gap - previous_gap)
    positive_gap_increase_normalized = float(
        np.clip(positive_gap_increase_raw, 0.0, 1.0)
    )
    actual_evaluations = int(
        expansion.metadata.get(
            "generated_child_count", expansion.unique_evaluations
        )
    )
    if actual_evaluations < expansion.unique_evaluations:
        raise ValueError(
            "generated evaluations cannot be fewer than unique children"
        )
    if actual_evaluations > expansion.normalization_capacity:
        raise ValueError(
            "generated evaluations cannot exceed normalization_capacity"
        )
    if expansion.normalization_capacity == 0:
        evaluation_fraction = 0.0
    else:
        evaluation_fraction = float(
            actual_evaluations / expansion.normalization_capacity
        )

    valid_component = config.valid_gain_weight * valid_gain_normalized
    gap_component = -config.gap_increase_weight * positive_gap_increase_normalized
    excess_overlap = max(0.0, float(selected_overlap) - config.overlap_threshold)
    overlap_component = -config.overlap_weight * excess_overlap
    evaluation_component = -config.evaluation_cost_weight * evaluation_fraction
    unclipped_reward = (
        valid_component + gap_component + overlap_component + evaluation_component
    )
    reward = float(
        np.clip(unclipped_reward, -config.reward_clip, config.reward_clip)
    )
    components = {
        "valid_gain_raw": valid_gain_raw,
        "remaining_valid_hv_before_action": remaining_valid_hv,
        "valid_gain_normalized": valid_gain_normalized,
        "previous_train_valid_gap": previous_gap,
        "current_train_valid_gap": current_gap,
        "positive_gap_increase_raw": positive_gap_increase_raw,
        "positive_gap_increase_normalized": positive_gap_increase_normalized,
        "selected_overlap": float(selected_overlap),
        "overlap_threshold": float(config.overlap_threshold),
        "excess_overlap": excess_overlap,
        "unique_evaluations": float(expansion.unique_evaluations),
        "actual_evaluations": float(actual_evaluations),
        "evaluation_normalization_capacity": float(
            expansion.normalization_capacity
        ),
        "evaluation_fraction": evaluation_fraction,
        "weighted_valid_gain": float(valid_component),
        "weighted_gap_penalty": float(gap_component),
        "weighted_overlap_penalty": float(overlap_component),
        "weighted_evaluation_penalty": float(evaluation_component),
        "unclipped_reward": float(unclipped_reward),
        "reward": reward,
    }
    return reward, components


def run_contextual_search(
    initial_state: SearchState,
    *,
    controller: ContextualController,
    context_fn: ContextFunction,
    expand_fn: ExpandFunction,
    evaluate_fn: EvaluateFunction,
    valid_pos_indices: Any,
    stopper: Optional[StopFunction] = None,
    selector_fn: SelectorFunction = select_risk_diverse_parents,
    selector_kwargs: Optional[Mapping[str, Any]] = None,
    reward_config: Optional[RewardConfig] = None,
    allowed_actions_fn: Optional[AllowedActionsFunction] = None,
    commitment_config: Optional[CommitmentConfig] = None,
    action_neighborhood_radius: Optional[int] = None,
    action_neighborhood_unrestricted_decisions: int = 0,
) -> SearchResult:
    """Run contextual search with one-to-one action/reward attribution.

    The controller actions must be positive, unique, and strictly increasing;
    ``(5, 10, 15)`` remains the default but is not hard-coded into the search
    loop.  A pre-transition stop produces neither a selection nor an update.
    By contrast, ``EvaluationResult.terminal_reason`` ends the search only
    after the final action has received its reward update and trace record.
    """

    controller_actions = validate_expansion_actions(controller.actions)
    if action_neighborhood_radius is not None and (
        isinstance(action_neighborhood_radius, (bool, np.bool_))
        or not isinstance(action_neighborhood_radius, (int, np.integer))
        or action_neighborhood_radius < 0
    ):
        raise ValueError(
            "action_neighborhood_radius must be a non-negative integer or None"
        )
    if (
        isinstance(action_neighborhood_unrestricted_decisions, (bool, np.bool_))
        or not isinstance(
            action_neighborhood_unrestricted_decisions, (int, np.integer)
        )
        or action_neighborhood_unrestricted_decisions < 0
    ):
        raise ValueError(
            "action_neighborhood_unrestricted_decisions must be a "
            "non-negative integer"
        )
    if (
        action_neighborhood_radius is None
        and action_neighborhood_unrestricted_decisions != 0
    ):
        raise ValueError(
            "action_neighborhood_unrestricted_decisions requires "
            "action_neighborhood_radius"
        )
    if action_neighborhood_radius is not None:
        action_neighborhood_radius = int(action_neighborhood_radius)
    action_neighborhood_unrestricted_decisions = int(
        action_neighborhood_unrestricted_decisions
    )
    action_indices = {
        action: index for index, action in enumerate(controller_actions)
    }
    if allowed_actions_fn is None:
        def controller_effective_width_actions(
            current_state: SearchState,
            current_transitions: Sequence[Mapping[str, Any]],
        ) -> Tuple[int, ...]:
            return distinct_effective_width_actions(
                current_state,
                current_transitions,
                actions=controller_actions,
            )

        allowed_actions_fn = controller_effective_width_actions
    state = initial_state
    best_state = initial_state
    best_round = int(initial_state.round_index)
    best_valid_hv = float(initial_state.valid_hv)
    stop = stopper or DeterministicStopper()
    selector_kwargs = dict(selector_kwargs or {})
    reward_config = reward_config or RewardConfig()
    commitment_config = commitment_config or CommitmentConfig()
    transitions: list[Mapping[str, Any]] = []
    n_actions = 0
    n_updates = 0
    cumulative_unique_evaluations = 0
    cumulative_evaluations = 0
    cumulative_elapsed_s = 0.0
    stopped_after_transition = False
    stop_round_index = int(state.round_index)

    while True:
        # Independent stop check: no controller decision exists yet.
        stop_reason = stop(state, tuple(transitions))
        if stop_reason is not None:
            stopped_after_transition = False
            stop_round_index = int(state.round_index)
            break
        round_start = time.perf_counter()

        # Atomic transition begins.  Copy the observation so later state
        # mutation cannot silently change the controller's credited context.
        context = np.asarray(context_fn(state, tuple(transitions)), dtype=float)
        if context.ndim != 1 or not np.all(np.isfinite(context)):
            raise ValueError("context_fn must return a finite one-dimensional vector")
        context = np.array(context, copy=True)

        external_allowed_actions = tuple(
            int(action) for action in allowed_actions_fn(state, tuple(transitions))
        )
        if not external_allowed_actions:
            raise RuntimeError(
                "allowed_actions_fn returned no action after the stop check"
            )
        if any(
            action not in controller_actions
            for action in external_allowed_actions
        ):
            raise ValueError("allowed_actions_fn returned an unsupported action")
        allowed_actions = external_allowed_actions
        action_mask = {
            "enabled": action_neighborhood_radius is not None,
            "phase": "disabled",
            "radius": action_neighborhood_radius,
            "reference_action": None,
            "neighborhood_actions": list(controller_actions),
            "relaxed": False,
            "relaxation_reason": None,
        }
        if action_neighborhood_radius is not None:
            if len(transitions) < action_neighborhood_unrestricted_decisions:
                action_mask["phase"] = "unrestricted"
            else:
                if not transitions:
                    raise ValueError(
                        "local action masking requires a completed previous "
                        "transition; increase "
                        "action_neighborhood_unrestricted_decisions"
                    )
                reference_action = int(transitions[-1]["action"])
                if reference_action not in action_indices:
                    raise ValueError(
                        "previous transition contains an unsupported action"
                    )
                reference_index = action_indices[reference_action]
                lower = max(0, reference_index - action_neighborhood_radius)
                upper = min(
                    len(controller_actions),
                    reference_index + action_neighborhood_radius + 1,
                )
                neighborhood_actions = controller_actions[lower:upper]
                neighborhood_set = set(neighborhood_actions)
                constrained_actions = tuple(
                    action
                    for action in external_allowed_actions
                    if action in neighborhood_set
                )
                action_mask.update(
                    {
                        "phase": "local",
                        "reference_action": reference_action,
                        "neighborhood_actions": list(neighborhood_actions),
                    }
                )
                if constrained_actions:
                    allowed_actions = constrained_actions
                else:
                    # Search feasibility takes precedence near exhaustion or
                    # under a hard budget.  Relax deterministically to the
                    # closest externally feasible action and record it.
                    nearest_action = min(
                        external_allowed_actions,
                        key=lambda action: (
                            abs(action_indices[action] - reference_index),
                            action_indices[action],
                        ),
                    )
                    allowed_actions = (nearest_action,)
                    action_mask.update(
                        {
                            "relaxed": True,
                            "relaxation_reason": (
                                "empty_external_neighborhood_intersection"
                            ),
                        }
                    )
        action = int(
            controller.select(context, allowed_actions=allowed_actions)
        )
        n_actions += 1
        if action not in allowed_actions:
            raise ValueError(f"controller returned unsupported action {action!r}")

        selection = selector_fn(
            state.candidate_solutions,
            state.candidate_coverages,
            k=action,
            prev_solutions=state.front_solutions,
            prev_coverages=state.front_coverages,
            valid_pos_indices=valid_pos_indices,
            **selector_kwargs,
        )
        selected_overlap = mean_selected_overlap(selection.coverages)
        expansion = expand_fn(selection, state, action)
        cumulative_unique_evaluations += expansion.unique_evaluations
        round_number_of_evaluations = int(
            expansion.metadata.get(
                "generated_child_count", expansion.unique_evaluations
            )
        )
        cumulative_evaluations += round_number_of_evaluations
        evaluation = evaluate_fn(expansion, state, action)
        reward, reward_components = compute_transition_reward(
            state,
            evaluation,
            selected_overlap=selected_overlap,
            expansion=expansion,
            config=reward_config,
        )
        previous_redundant_streak = (
            int(transitions[-1]["commitment"]["redundant_streak"])
            if transitions
            else 0
        )
        commitment = classify_commitment_transition(
            state,
            evaluation,
            selected_overlap=selected_overlap,
            previous_redundant_streak=previous_redundant_streak,
            config=commitment_config,
        )

        # Credit is assigned to the exact observation and action that caused
        # this evaluation, including when it is the terminal transition.
        controller.update(context, action, reward)
        n_updates += 1
        round_elapsed_s = float(time.perf_counter() - round_start)
        cumulative_elapsed_s += round_elapsed_s

        next_state = SearchState(
            round_index=state.round_index + 1,
            candidate_solutions=evaluation.candidate_solutions,
            candidate_coverages=evaluation.candidate_coverages,
            front_solutions=evaluation.front_solutions,
            front_coverages=evaluation.front_coverages,
            train_hv=float(evaluation.train_hv),
            valid_hv=float(evaluation.valid_hv),
            metrics=evaluation.metrics,
        )
        if float(evaluation.valid_hv) > best_valid_hv:
            best_valid_hv = float(evaluation.valid_hv)
            best_state = next_state
            best_round = int(next_state.round_index)
        transitions.append(
            {
                "round": int(state.round_index),
                "event_order": [
                    "observe",
                    "select_action",
                    "select_parents",
                    "expand",
                    "evaluate",
                    "compute_reward",
                    "update",
                    "log",
                ],
                "context": context.tolist(),
                "action": action,
                "external_allowed_actions": list(external_allowed_actions),
                "allowed_actions": list(allowed_actions),
                "action_mask": action_mask,
                "pre": {
                    "train_hv": float(state.train_hv),
                    "valid_hv": float(state.valid_hv),
                    "metrics": dict(state.metrics),
                    "candidate_count": len(state.candidate_solutions),
                    "reference_front_count": len(state.front_solutions),
                },
                "selected_indices": [int(i) for i in selection.selected_indices],
                "selected_rule_indices": [
                    np.flatnonzero(solution[:-2] > 0.5).astype(int).tolist()
                    for solution in selection.solutions
                ],
                "selected_count": len(selection.selected_indices),
                "selected_overlap": float(selected_overlap),
                "selector": selection.diagnostics,
                "expansion": {
                    "unique_evaluations": expansion.unique_evaluations,
                    "normalization_capacity": expansion.normalization_capacity,
                    "cumulative_unique_evaluations": (
                        cumulative_unique_evaluations
                    ),
                    "number_of_evaluations": round_number_of_evaluations,
                    "cumulative_evaluations": cumulative_evaluations,
                    "metadata": dict(expansion.metadata),
                },
                "evaluation": {
                    "train_hv": float(evaluation.train_hv),
                    "valid_hv": float(evaluation.valid_hv),
                    "metrics": dict(evaluation.metrics),
                    "metadata": dict(evaluation.metadata),
                },
                "reward_components": reward_components,
                "reward": reward,
                "commitment": commitment,
                "round_elapsed_s": round_elapsed_s,
                "cumulative_elapsed_s": cumulative_elapsed_s,
                "checkpoint_updated": best_round == next_state.round_index,
                "terminal_reason": evaluation.terminal_reason,
            }
        )
        state = next_state

        if evaluation.terminal_reason is not None:
            stop_reason = str(evaluation.terminal_reason)
            stopped_after_transition = True
            stop_round_index = int(transitions[-1]["round"])
            break

    # This local invariant is independent of any internal controller trace.
    if not (len(transitions) == n_actions == n_updates):
        raise RuntimeError(
            "internal trace invariant violated: transitions, actions, and updates differ"
        )
    final_stop_event = {
        "event_type": "stop",
        "stop_reason": str(stop_reason),
        "after_transition": bool(stopped_after_transition),
        "round_index": int(stop_round_index),
        "n_actions": int(n_actions),
        "n_updates": int(n_updates),
        "n_transitions": int(len(transitions)),
        "cumulative_evaluations": int(cumulative_evaluations),
        "cumulative_unique_evaluations": int(
            cumulative_unique_evaluations
        ),
        "cumulative_elapsed_s": float(cumulative_elapsed_s),
        "train_hv": float(state.train_hv),
        "valid_hv": float(state.valid_hv),
        "candidate_count": int(len(state.candidate_solutions)),
    }
    return SearchResult(
        final_state=state,
        best_state=best_state,
        best_round=best_round,
        transitions=tuple(transitions),
        stop_reason=str(stop_reason),
        n_actions=n_actions,
        n_updates=n_updates,
        final_stop_event=final_stop_event,
    )
