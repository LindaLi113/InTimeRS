"""A compact contextual LinUCB controller for Pareto-search control.

The intended use case has a short horizon (roughly 20--50 decisions) and a
small ordered action set, for example several increasing expansion widths.  A
disjoint LinUCB model would split those few observations across independent
linear models.  This implementation instead shares one ridge-regression model
across actions using the feature map

    phi(x, a) = [1, x, z(a), z(a)^2, z(a) * x],

where ``z(a)`` is a normalized scalar action value.  The quadratic action term
allows the middle action to be optimal; the interaction term makes the action
ranking depend on context.  The resulting model has ``2*d + 3`` parameters,
which is deliberately small for the target horizon.

Contexts should already be on comparable, bounded scales.  The controller is
independent of the benchmark loop so that action/reward timing can be tested
before integration.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Hashable, Iterable, Mapping, Optional, Sequence

import numpy as np


class FixedWidthController:
    """Deterministic fixed-width controller with budget-aware fallback.

    ``k`` is the nominal expansion width.  When that width is unavailable in
    ``allowed_actions``, :meth:`select` chooses the largest allowed width not
    exceeding ``k``.  If every allowed width exceeds ``k``, it chooses the
    smallest allowed width.  This keeps the policy deterministic while
    respecting the hard-budget action mask supplied by
    :func:`contextual_search.run_contextual_search`.

    The controller intentionally exposes the same audit fields as
    :class:`ContextualLinUCBController`.  It observes rewards only to preserve
    one-to-one decision/update traces; rewards do not alter future actions.
    """

    def __init__(
        self,
        k: int,
        *,
        actions: Iterable[int] = (5, 10, 15),
        context_dim: Optional[int] = None,
    ) -> None:
        raw_actions = tuple(actions)
        if not raw_actions:
            raise ValueError("actions must not be empty")
        if any(
            not isinstance(action, (int, np.integer)) or isinstance(action, bool)
            for action in raw_actions
        ):
            raise ValueError("actions must contain only integer widths")
        self.actions = tuple(int(action) for action in raw_actions)
        if len(set(self.actions)) != len(self.actions):
            raise ValueError("actions must be unique")
        if any(action <= 0 for action in self.actions):
            raise ValueError("actions must be positive")
        if any(
            left >= right for left, right in zip(self.actions, self.actions[1:])
        ):
            raise ValueError("actions must be strictly increasing")
        if not isinstance(k, (int, np.integer)) or isinstance(k, bool):
            raise ValueError("k must be an integer width")
        self.k = int(k)
        if self.k not in self.actions:
            raise ValueError("k must be one of the configured actions")
        self.target_k = self.k

        if context_dim is not None:
            if (
                not isinstance(context_dim, (int, np.integer))
                or isinstance(context_dim, bool)
                or context_dim <= 0
            ):
                raise ValueError("context_dim must be a positive integer or None")
            context_dim = int(context_dim)
        self.context_dim = context_dim

        values = np.asarray(self.actions, dtype=float)
        centered = values - float(np.mean(values))
        scale = float(np.max(np.abs(centered)))
        self.action_values = {
            action: (0.0 if scale <= 1e-12 else float(centered[i] / scale))
            for i, action in enumerate(self.actions)
        }

        self.t = 0
        self.n_updates = 0
        self.last_action: Optional[int] = None
        self.selection_counts = defaultdict(int)
        self.update_counts = defaultdict(int)
        self.action_trace: list[int] = []
        self.decision_trace: list[dict[str, Any]] = []
        self.update_trace: list[dict[str, Any]] = []
        self.reward_trace: list[float] = []

    def _coerce_context(
        self, context: Sequence[float] | np.ndarray
    ) -> np.ndarray:
        x = np.asarray(context, dtype=float)
        if x.ndim != 1:
            raise ValueError("context must be one-dimensional")
        if self.context_dim is not None and x.shape[0] != self.context_dim:
            raise ValueError(
                f"context must have shape ({self.context_dim},), got {x.shape}"
            )
        if not np.all(np.isfinite(x)):
            raise ValueError("context must contain only finite values")
        return np.array(x, dtype=float, copy=True)

    def _coerce_allowed_actions(
        self, allowed_actions: Optional[Iterable[int]]
    ) -> tuple[int, ...]:
        if allowed_actions is None:
            return self.actions
        raw_allowed = tuple(allowed_actions)
        if not raw_allowed:
            raise ValueError("allowed_actions must not be empty")
        if any(
            not isinstance(action, (int, np.integer)) or isinstance(action, bool)
            for action in raw_allowed
        ):
            raise ValueError("allowed_actions must contain only integer widths")
        allowed = tuple(int(action) for action in raw_allowed)
        if len(set(allowed)) != len(allowed):
            raise ValueError("allowed_actions must be unique")
        unknown = [action for action in allowed if action not in self.actions]
        if unknown:
            raise ValueError(f"unknown allowed actions: {unknown!r}")
        return allowed

    def select(
        self,
        context: Sequence[float] | np.ndarray,
        *,
        allowed_actions: Optional[Iterable[int]] = None,
    ) -> int:
        """Return the fixed width or its deterministic budget fallback."""
        x = self._coerce_context(context)
        allowed = self._coerce_allowed_actions(allowed_actions)
        no_wider_than_target = [action for action in allowed if action <= self.k]
        if no_wider_than_target:
            chosen_action = max(no_wider_than_target)
            reason = (
                "target_available"
                if chosen_action == self.k
                else "nearest_allowed_not_exceeding_target"
            )
        else:
            chosen_action = min(allowed)
            reason = "minimum_allowed_above_target"

        allowed_set = set(allowed)
        self.t += 1
        self.last_action = chosen_action
        self.selection_counts[chosen_action] += 1
        self.action_trace.append(chosen_action)
        self.decision_trace.append(
            {
                "t": self.t,
                "context": x.tolist(),
                "action": chosen_action,
                "action_value": self.action_values[chosen_action],
                "target_k": self.k,
                "policy": "fixed_width",
                "fallback_used": chosen_action != self.k,
                "selection_reason": reason,
                "warmup": False,
                "allowed_actions": list(allowed),
                "candidates": [
                    {
                        "action": action,
                        "allowed": action in allowed_set,
                        "at_or_below_target": action <= self.k,
                        "distance_to_target": abs(action - self.k),
                    }
                    for action in self.actions
                ],
            }
        )
        return chosen_action

    def update(
        self,
        context: Sequence[float] | np.ndarray,
        action: int,
        reward: float,
    ) -> None:
        """Record the observed reward without changing the fixed policy."""
        x = self._coerce_context(context)
        if (
            not isinstance(action, (int, np.integer))
            or isinstance(action, bool)
            or int(action) not in self.actions
        ):
            raise ValueError(f"unknown action: {action!r}")
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        action = int(action)
        reward = float(reward)
        self.n_updates += 1
        self.update_counts[action] += 1
        self.reward_trace.append(reward)
        self.update_trace.append(
            {
                "update": self.n_updates,
                "context": x.tolist(),
                "action": action,
                "action_value": self.action_values[action],
                "target_k": self.k,
                "policy": "fixed_width",
                "reward": reward,
            }
        )


class ContextualLinUCBController:
    """Shared contextual LinUCB for a small ordered action set.

    Parameters
    ----------
    actions:
        Unique, hashable actions.  When ``action_values`` is omitted, their
        order is interpreted as increasing control intensity and mapped
        evenly to ``[-1, 1]``.
    context_dim:
        Number of context features expected by :meth:`select` and
        :meth:`update`.
    action_values:
        Optional mapping ``action -> scalar`` or a sequence aligned with
        ``actions``.  Numeric values are centered and scaled to ``[-1, 1]``.
    alpha:
        LinUCB exploration coefficient.
    ridge:
        Positive ridge coefficient used to initialize the design matrix.
        A value greater than one is a useful conservative default for short
        search trajectories.
    warm_start:
        If true, select every action once before using UCB scores.
    warm_start_order:
        Optional permutation of ``actions`` used for forced initial exploration.
        When omitted, the declared action order is used.  Fixing this order is
        important in short search trajectories because an action can change
        the candidates available to later actions.
    seed:
        Seed controlling random tie breaks after forced initial exploration.

    Notes
    -----
    ``select(context)`` records a decision but does not update the model.
    Call ``update(the_same_context, selected_action, observed_reward)`` only
    after the consequence of that action has been observed.  Keeping the two
    calls separate makes delayed credit assignment explicit.
    """

    def __init__(
        self,
        actions: Iterable[Hashable],
        context_dim: int,
        *,
        action_values: Optional[Mapping[Hashable, float] | Sequence[float]] = None,
        alpha: float = 0.5,
        ridge: float = 2.0,
        warm_start: bool = True,
        warm_start_order: Optional[Sequence[Hashable]] = None,
        seed: int = 0,
    ) -> None:
        self.actions = tuple(actions)
        if len(self.actions) < 2:
            raise ValueError("at least two actions are required")
        if len(set(self.actions)) != len(self.actions):
            raise ValueError("actions must be unique and hashable")
        if not isinstance(context_dim, (int, np.integer)) or context_dim <= 0:
            raise ValueError("context_dim must be a positive integer")
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and non-negative")
        if not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("ridge must be finite and positive")

        self.context_dim = int(context_dim)
        self.alpha = float(alpha)
        self.ridge = float(ridge)
        self.warm_start = bool(warm_start)
        self.rng = np.random.default_rng(seed)

        raw_action_values = self._coerce_action_values(action_values)
        centered = raw_action_values - float(np.mean(raw_action_values))
        scale = float(np.max(np.abs(centered)))
        if scale <= 1e-12:
            raise ValueError("action_values must distinguish at least two actions")
        normalized = centered / scale
        self.action_values = {
            action: float(normalized[i]) for i, action in enumerate(self.actions)
        }

        # [1, x, z, z^2, z*x]
        self.feature_dim = 2 * self.context_dim + 3
        self.A = self.ridge * np.eye(self.feature_dim, dtype=float)
        self.b = np.zeros(self.feature_dim, dtype=float)

        self.t = 0
        self.n_updates = 0
        self.selection_counts = defaultdict(int)
        self.update_counts = defaultdict(int)

        if warm_start_order is None:
            self._warm_actions = self.actions
        else:
            self._warm_actions = tuple(warm_start_order)
            if (
                len(self._warm_actions) != len(self.actions)
                or set(self._warm_actions) != set(self.actions)
            ):
                raise ValueError("warm_start_order must be a permutation of actions")

        # JSON-friendly traces except that an action itself may be a custom
        # hashable object.  Integration code can stringify it when serializing.
        self.action_trace: list[Hashable] = []
        self.decision_trace: list[dict[str, Any]] = []
        self.update_trace: list[dict[str, Any]] = []
        self.reward_trace: list[float] = []

    def _coerce_action_values(
        self,
        action_values: Optional[Mapping[Hashable, float] | Sequence[float]],
    ) -> np.ndarray:
        if action_values is None:
            values = np.linspace(-1.0, 1.0, num=len(self.actions), dtype=float)
        elif isinstance(action_values, Mapping):
            missing = [action for action in self.actions if action not in action_values]
            if missing:
                raise ValueError(f"missing action_values for actions: {missing!r}")
            values = np.asarray([action_values[action] for action in self.actions], dtype=float)
        else:
            values = np.asarray(action_values, dtype=float)
            if values.ndim != 1 or len(values) != len(self.actions):
                raise ValueError("action_values must align one-to-one with actions")

        if values.ndim != 1 or len(values) != len(self.actions):
            raise ValueError("action_values must align one-to-one with actions")
        if not np.all(np.isfinite(values)):
            raise ValueError("action_values must be finite")
        return values

    def _coerce_context(self, context: Sequence[float] | np.ndarray) -> np.ndarray:
        x = np.asarray(context, dtype=float)
        if x.ndim != 1 or x.shape[0] != self.context_dim:
            raise ValueError(
                f"context must have shape ({self.context_dim},), got {x.shape}"
            )
        if not np.all(np.isfinite(x)):
            raise ValueError("context must contain only finite values")
        return np.array(x, dtype=float, copy=True)

    def _joint_features(self, context: np.ndarray, action: Hashable) -> np.ndarray:
        if action not in self.action_values:
            raise ValueError(f"unknown action: {action!r}")
        z = self.action_values[action]
        return np.concatenate(
            (
                np.ones(1, dtype=float),
                context,
                np.asarray([z, z * z], dtype=float),
                z * context,
            )
        )

    def _model_parameters(self) -> np.ndarray:
        try:
            return np.linalg.solve(self.A, self.b)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("LinUCB design matrix is singular") from exc

    def predict(
        self,
        context: Sequence[float] | np.ndarray,
        action: Hashable,
    ) -> tuple[float, float, float]:
        """Return ``(mean, confidence_bonus, ucb_score)`` for one action."""
        x = self._coerce_context(context)
        phi = self._joint_features(x, action)
        theta = self._model_parameters()
        try:
            solved = np.linalg.solve(self.A, phi)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("LinUCB design matrix is singular") from exc
        variance = max(0.0, float(phi @ solved))
        mean = float(theta @ phi)
        bonus = self.alpha * float(np.sqrt(variance))
        return mean, bonus, mean + bonus

    def select(
        self,
        context: Sequence[float] | np.ndarray,
        *,
        allowed_actions: Optional[Iterable[Hashable]] = None,
    ) -> Hashable:
        """Select an allowed action and append a decision trace.

        ``allowed_actions`` is used when nominal widths become equivalent near
        search exhaustion or when a hard evaluation budget rules out a wider
        batch.  Disallowed actions are still scored for auditability but cannot
        be selected or satisfy forced initial exploration.
        """
        x = self._coerce_context(context)
        if allowed_actions is None:
            allowed = self.actions
        else:
            allowed = tuple(allowed_actions)
            if not allowed:
                raise ValueError("allowed_actions must not be empty")
            if len(set(allowed)) != len(allowed):
                raise ValueError("allowed_actions must be unique")
            unknown = [action for action in allowed if action not in self.action_values]
            if unknown:
                raise ValueError(f"unknown allowed actions: {unknown!r}")
        allowed_set = set(allowed)
        candidates = []
        for action in self.actions:
            mean, bonus, score = self.predict(x, action)
            candidates.append(
                {
                    "action": action,
                    "mean": mean,
                    "bonus": bonus,
                    "score": score,
                    "allowed": action in allowed_set,
                }
            )

        warmup_action = None
        if self.warm_start:
            for action in self._warm_actions:
                if action in allowed_set and self.selection_counts[action] == 0:
                    warmup_action = action
                    break

        if warmup_action is not None:
            chosen_action = warmup_action
            is_warmup = True
        else:
            allowed_candidates = [
                candidate for candidate in candidates if candidate["allowed"]
            ]
            scores = np.asarray([candidate["score"] for candidate in allowed_candidates])
            best = np.flatnonzero(
                np.isclose(scores, np.max(scores), rtol=1e-12, atol=1e-12)
            )
            chosen_index = int(self.rng.choice(best))
            chosen_action = allowed_candidates[chosen_index]["action"]
            is_warmup = False

        selected_candidate = next(
            candidate for candidate in candidates if candidate["action"] == chosen_action
        )
        self.t += 1
        self.selection_counts[chosen_action] += 1
        self.action_trace.append(chosen_action)
        self.decision_trace.append(
            {
                "t": self.t,
                "context": x.tolist(),
                "action": chosen_action,
                "action_value": self.action_values[chosen_action],
                "mean": selected_candidate["mean"],
                "bonus": selected_candidate["bonus"],
                "score": selected_candidate["score"],
                "warmup": is_warmup,
                "allowed_actions": list(allowed),
                "candidates": [dict(candidate) for candidate in candidates],
            }
        )
        return chosen_action

    def update(
        self,
        context: Sequence[float] | np.ndarray,
        action: Hashable,
        reward: float,
    ) -> None:
        """Update the shared linear model with an observed action reward."""
        x = self._coerce_context(context)
        if action not in self.action_values:
            raise ValueError(f"unknown action: {action!r}")
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")

        phi = self._joint_features(x, action)
        reward = float(reward)
        self.A += np.outer(phi, phi)
        self.b += reward * phi
        self.n_updates += 1
        self.update_counts[action] += 1
        self.reward_trace.append(reward)
        self.update_trace.append(
            {
                "update": self.n_updates,
                "context": x.tolist(),
                "action": action,
                "action_value": self.action_values[action],
                "reward": reward,
            }
        )
