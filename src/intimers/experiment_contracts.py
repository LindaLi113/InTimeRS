"""Shared execution contracts for paper-facing benchmark cells.

This module deliberately contains no optimizer logic.  It defines the
canonical identity carried by one write-once attempt, the common evaluation
ledger emitted by every paper method, and the state gate that keeps test data
unavailable until a validation-selected checkpoint has been frozen.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re
from typing import Any, Callable, Mapping, Optional, TypeVar


RUN_IDENTITY_SCHEMA = "automining-run-identity-v1"
EVALUATION_LEDGER_SCHEMA = "automining-evaluation-ledger-v1"
SEARCH_LEDGER_SCHEMA = "automining-search-ledger-snapshot-v1"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_T = TypeVar("_T")


def _strict_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_json(payload: Any) -> str:
    return hashlib.sha256(_strict_json_bytes(payload)).hexdigest()


def _require_nonempty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _require_nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


@dataclass(frozen=True)
class RunIdentity:
    """Canonical identity of one semantic cell attempt.

    ``run_spec_sha256`` identifies the semantic experiment cell.  ``attempt``
    is deliberately outside that semantic hash so a failed attempt can be
    retried without changing the experimental configuration.
    """

    run_spec_sha256: str
    phase: str
    dataset_id: str
    trial_id: int
    paper_method_id: str
    backend_method_id: str
    attempt: int
    data_manifest_sha256: str

    def __post_init__(self) -> None:
        _require_sha256(self.run_spec_sha256, "run_spec_sha256")
        _require_nonempty_string(self.phase, "phase")
        _require_nonempty_string(self.dataset_id, "dataset_id")
        _require_nonempty_string(self.paper_method_id, "paper_method_id")
        _require_nonempty_string(self.backend_method_id, "backend_method_id")
        _require_sha256(self.data_manifest_sha256, "data_manifest_sha256")
        if (
            isinstance(self.trial_id, bool)
            or not isinstance(self.trial_id, int)
            or self.trial_id <= 0
        ):
            raise ValueError("trial_id must be a positive integer")
        if (
            isinstance(self.attempt, bool)
            or not isinstance(self.attempt, int)
            or self.attempt <= 0
        ):
            raise ValueError("attempt must be a positive integer")

    @property
    def canonical_run_id(self) -> str:
        return f"{self.run_spec_sha256}.attempt_{self.attempt:03d}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": RUN_IDENTITY_SCHEMA,
            **asdict(self),
            "canonical_run_id": self.canonical_run_id,
        }

    @property
    def sha256(self) -> str:
        return _sha256_json(self.as_dict())

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "RunIdentity":
        if not isinstance(payload, Mapping):
            raise ValueError("run identity must be an object")
        if payload.get("schema") != RUN_IDENTITY_SCHEMA:
            raise ValueError("run identity schema is invalid")
        identity = cls(
            run_spec_sha256=payload.get("run_spec_sha256"),
            phase=payload.get("phase"),
            dataset_id=payload.get("dataset_id"),
            trial_id=payload.get("trial_id"),
            paper_method_id=payload.get("paper_method_id"),
            backend_method_id=payload.get("backend_method_id"),
            attempt=payload.get("attempt"),
            data_manifest_sha256=payload.get("data_manifest_sha256"),
        )
        if payload.get("canonical_run_id") != identity.canonical_run_id:
            raise ValueError("canonical_run_id does not match the run identity")
        return identity

    def assert_context(
        self,
        *,
        dataset_id: str,
        trial_id: int,
        backend_method_id: str,
        data_manifest_sha256: str,
    ) -> None:
        observed = (
            str(dataset_id),
            int(trial_id),
            str(backend_method_id),
            str(data_manifest_sha256),
        )
        expected = (
            self.dataset_id,
            self.trial_id,
            self.backend_method_id,
            self.data_manifest_sha256,
        )
        if observed != expected:
            raise ValueError(
                "run identity does not match benchmark dispatch/data context: "
                f"expected={expected!r}, observed={observed!r}"
            )


@dataclass(frozen=True)
class SearchLedgerSnapshot:
    """Monotone counters available after every paired subset evaluation."""

    attempted_proposals_cumulative: int
    paired_subset_evaluations_cumulative: int
    train_objective_calls_cumulative: int
    validation_objective_calls_cumulative: int
    unique_subset_bitvectors_cumulative: int
    cache_hits_cumulative: int
    duplicate_evaluations_cumulative: int
    initialization_evaluations_cumulative: int
    number_of_evaluations_cumulative: int

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            _require_nonnegative_int(value, name)
        if self.paired_subset_evaluations_cumulative != (
            self.initialization_evaluations_cumulative
            + self.number_of_evaluations_cumulative
        ):
            raise ValueError("paired evaluations must equal initialization + child")
        if self.attempted_proposals_cumulative != self.number_of_evaluations_cumulative:
            raise ValueError("current five-method contract evaluates every child proposal")
        if self.train_objective_calls_cumulative != self.paired_subset_evaluations_cumulative:
            raise ValueError("train objective calls must equal paired evaluations")
        if (
            self.validation_objective_calls_cumulative
            != self.paired_subset_evaluations_cumulative
        ):
            raise ValueError("validation objective calls must equal paired evaluations")
        if self.cache_hits_cumulative != 0:
            raise ValueError("current five-method contract has no shared result cache")
        if (
            self.unique_subset_bitvectors_cumulative
            + self.duplicate_evaluations_cumulative
            != self.paired_subset_evaluations_cumulative
        ):
            raise ValueError("unique + duplicate evaluations must equal paired evaluations")

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": SEARCH_LEDGER_SCHEMA,
            "proposal_scope": "child_candidates_submitted_for_evaluation",
            **asdict(self),
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "SearchLedgerSnapshot":
        if not isinstance(payload, Mapping) or payload.get("schema") != SEARCH_LEDGER_SCHEMA:
            raise ValueError("search ledger snapshot schema is invalid")
        if payload.get("proposal_scope") != "child_candidates_submitted_for_evaluation":
            raise ValueError("search ledger proposal_scope is invalid")
        names = cls.__dataclass_fields__.keys()
        return cls(**{name: payload.get(name) for name in names})

    def assert_monotone_after(self, previous: Optional["SearchLedgerSnapshot"]) -> None:
        if previous is None:
            return
        for name in self.__dataclass_fields__:
            if getattr(self, name) < getattr(previous, name):
                raise ValueError(f"search ledger counter decreased: {name}")


@dataclass(frozen=True)
class EvaluationLedger:
    """Final common evaluation ledger for every successful paper method."""

    evaluation_budget_B: int
    attempted_proposals: int
    paired_subset_evaluations: int
    train_objective_calls: int
    validation_objective_calls: int
    test_objective_calls: int
    test_evaluation_batches: int
    unique_subset_bitvectors: int
    cache_hits: int
    duplicate_evaluations: int
    initialization_evaluations: int
    number_of_evaluations: int
    unused_evaluation_budget: int
    wall_clock_seconds: float
    peak_memory_bytes: int

    def __post_init__(self) -> None:
        integer_fields = {
            name: value
            for name, value in asdict(self).items()
            if name not in {"wall_clock_seconds"}
        }
        for name, value in integer_fields.items():
            _require_nonnegative_int(value, name)
        if not math.isfinite(float(self.wall_clock_seconds)) or self.wall_clock_seconds < 0:
            raise ValueError("wall_clock_seconds must be finite and non-negative")
        snapshot = self.search_snapshot()
        if self.number_of_evaluations > self.evaluation_budget_B:
            raise ValueError("evaluations exceed evaluation_budget_B")
        if self.unused_evaluation_budget != (
            self.evaluation_budget_B - self.number_of_evaluations
        ):
            raise ValueError("unused evaluation budget is inconsistent")
        if self.test_evaluation_batches != 1:
            raise ValueError("a successful run must execute exactly one test batch")
        if self.test_objective_calls <= 0:
            raise ValueError("a successful test batch must evaluate at least one subset")
        # Keep the local name alive for clarity and static analyzers.
        if snapshot.paired_subset_evaluations_cumulative != self.paired_subset_evaluations:
            raise AssertionError("unreachable inconsistent search snapshot")

    def search_snapshot(self) -> SearchLedgerSnapshot:
        return SearchLedgerSnapshot(
            attempted_proposals_cumulative=self.attempted_proposals,
            paired_subset_evaluations_cumulative=self.paired_subset_evaluations,
            train_objective_calls_cumulative=self.train_objective_calls,
            validation_objective_calls_cumulative=self.validation_objective_calls,
            unique_subset_bitvectors_cumulative=self.unique_subset_bitvectors,
            cache_hits_cumulative=self.cache_hits,
            duplicate_evaluations_cumulative=self.duplicate_evaluations,
            initialization_evaluations_cumulative=self.initialization_evaluations,
            number_of_evaluations_cumulative=self.number_of_evaluations,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": EVALUATION_LEDGER_SCHEMA,
            "budget_scope": "number_of_evaluations_excluding_initialization",
            "proposal_scope": "child_candidates_submitted_for_evaluation",
            **asdict(self),
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "EvaluationLedger":
        if not isinstance(payload, Mapping) or payload.get("schema") != EVALUATION_LEDGER_SCHEMA:
            raise ValueError("evaluation ledger schema is invalid")
        if payload.get("budget_scope") != "number_of_evaluations_excluding_initialization":
            raise ValueError("evaluation ledger budget_scope is invalid")
        if payload.get("proposal_scope") != "child_candidates_submitted_for_evaluation":
            raise ValueError("evaluation ledger proposal_scope is invalid")
        names = cls.__dataclass_fields__.keys()
        return cls(**{name: payload.get(name) for name in names})


class FinalTestEvaluationGate:
    """State machine enforcing checkpoint-first, single-batch test access."""

    def __init__(self) -> None:
        self._checkpoint_sha256: Optional[str] = None
        self._test_loaded = False
        self._batch_started = False
        self._batch_completed = False
        self._test_objective_calls = 0

    @property
    def checkpoint_frozen(self) -> bool:
        return self._checkpoint_sha256 is not None

    def freeze_checkpoint(self, checkpoint_identity: Mapping[str, Any]) -> str:
        if self.checkpoint_frozen:
            raise RuntimeError("the final checkpoint is already frozen")
        if not isinstance(checkpoint_identity, Mapping) or not checkpoint_identity:
            raise ValueError("checkpoint_identity must be a non-empty object")
        self._checkpoint_sha256 = _sha256_json(dict(checkpoint_identity))
        return self._checkpoint_sha256

    def load_test_once(self, loader: Callable[[], _T]) -> _T:
        if not self.checkpoint_frozen:
            raise RuntimeError("test data cannot be loaded before checkpoint freeze")
        if self._test_loaded:
            raise RuntimeError("test data may be loaded only once")
        value = loader()
        self._test_loaded = True
        return value

    def begin_test_batch(self, *, subset_count: int) -> None:
        if not self._test_loaded:
            raise RuntimeError("test evaluation requires a completed test-data load")
        if self._batch_started:
            raise RuntimeError("the final test evaluation batch may run only once")
        count = _require_nonnegative_int(subset_count, "subset_count")
        if count <= 0:
            raise ValueError("the final test batch must contain at least one subset")
        self._batch_started = True
        self._test_objective_calls = count

    def complete_test_batch(self) -> None:
        if not self._batch_started or self._batch_completed:
            raise RuntimeError("there is no open final test batch to complete")
        self._batch_completed = True

    def assert_complete(self) -> None:
        if not (
            self.checkpoint_frozen
            and self._test_loaded
            and self._batch_started
            and self._batch_completed
        ):
            raise RuntimeError("final test evaluation state is incomplete")

    @property
    def test_objective_calls(self) -> int:
        self.assert_complete()
        return int(self._test_objective_calls)

    @property
    def test_evaluation_batches(self) -> int:
        self.assert_complete()
        return 1

    def audit_dict(self) -> dict[str, Any]:
        self.assert_complete()
        return {
            "checkpoint_sha256": self._checkpoint_sha256,
            "checkpoint_frozen_before_test_load": True,
            "test_data_loads": 1,
            "test_evaluation_batches": 1,
            "test_objective_calls": int(self._test_objective_calls),
        }


__all__ = [
    "EVALUATION_LEDGER_SCHEMA",
    "EvaluationLedger",
    "FinalTestEvaluationGate",
    "RUN_IDENTITY_SCHEMA",
    "RunIdentity",
    "SEARCH_LEDGER_SCHEMA",
    "SearchLedgerSnapshot",
]
