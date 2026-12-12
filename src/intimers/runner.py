"""Single-method runner for the frozen InTimeRS experiments."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time
import tracemalloc
from typing import Any, Mapping, Sequence

import numpy as np
from pyroaring import BitMap

from .checkpoint_front_recorder import CheckpointFrontRecorder
from .contextual_controller import ContextualLinUCBController
from .contextual_search import (
    CommitmentConfig,
    DeterministicStopper,
    RewardConfig,
    StopConfig,
    validate_expansion_actions,
)
from .coverage_io import FrozenCoverageBundle, sha256_file
from .front_artifacts import build_final_front_artifacts
from .front_evolution import (
    FrontRecorderConfig,
    effective_rule_pool_sha256,
    read_npz_snapshots,
    select_earliest_max_validation_checkpoint,
)
from .quality_first_selector import select_quality_first_parents
from .risk_diversity_selector import hypervolume_2d
from .search_adapter import InTimeRSSearchAdapter, SearchPrimitives
from .search_primitives import (
    gen_next_solutions,
    init_singletons,
    pareto_solutions,
)


CONTEXT_DIM = 7


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, set):
        return [_json_safe(item) for item in sorted(value)]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("result payload must not contain NaN or infinity")
    return value


def _canonical_hash(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        _json_safe(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def igd_plus(
    reference: Sequence[Sequence[float]],
    approximation: Sequence[Sequence[float]],
) -> float:
    """Compute maximization IGD+ (only objective deficits contribute)."""

    if not reference or not approximation:
        raise ValueError("IGD+ requires non-empty reference and approximation fronts")
    total = 0.0
    for target in reference:
        total += min(
            math.sqrt(
                sum(
                    max(float(target_i) - float(candidate_i), 0.0) ** 2
                    for target_i, candidate_i in zip(target, candidate)
                )
            )
            for candidate in approximation
        )
    return float(total / len(reference))


def _solution_coverages(
    solutions: np.ndarray,
    train_coverages: Sequence[BitMap],
    validation_coverages: Sequence[BitMap],
) -> list[tuple[BitMap, BitMap]]:
    result: list[tuple[BitMap, BitMap]] = []
    for solution in np.asarray(solutions, dtype=float):
        train = BitMap()
        validation = BitMap()
        for rule_index in np.flatnonzero(solution[:-2] > 0.5):
            train |= train_coverages[int(rule_index)]
            validation |= validation_coverages[int(rule_index)]
        result.append((train, validation))
    return result


def _test_rule_count(final_front: Mapping[str, Any]) -> float:
    records = final_front["checkpoint_solutions"]
    indices = final_front["pareto_fronts"]["test"][
        "min_rule_representative_checkpoint_indices"
    ]
    if not indices:
        return 0.0
    return float(np.mean([int(records[index]["rule_count"]) for index in indices]))


def _train_rule_count(final_front: Mapping[str, Any]) -> float:
    records = final_front["checkpoint_solutions"]
    indices = final_front["pareto_fronts"]["train"][
        "min_rule_representative_checkpoint_indices"
    ]
    if not indices:
        return 0.0
    return float(np.mean([int(records[index]["rule_count"]) for index in indices]))


def _runtime_objects(parameters: Mapping[str, Any], *, seed: int) -> Mapping[str, Any]:
    actions = validate_expansion_actions(parameters["actions"])
    action_values = tuple(float(value) for value in parameters["action_values"])
    if len(actions) != len(action_values):
        raise ValueError("action_values must align with actions")
    warm_start_order = tuple(int(value) for value in parameters["warm_start_order"])
    controller = ContextualLinUCBController(
        actions=actions,
        context_dim=CONTEXT_DIM,
        action_values=action_values,
        alpha=float(parameters["alpha"]),
        ridge=float(parameters["ridge"]),
        warm_start=bool(parameters["warm_start"]),
        warm_start_order=warm_start_order,
        seed=int(seed),
    )
    reward = RewardConfig(
        valid_gain_weight=float(parameters["reward_valid_gain_weight"]),
        gap_increase_weight=float(parameters["reward_gap_increase_weight"]),
        overlap_weight=float(parameters["reward_overlap_weight"]),
        overlap_threshold=float(parameters["reward_overlap_threshold"]),
        evaluation_cost_weight=float(parameters["reward_evaluation_cost_weight"]),
        remaining_hv_floor=float(parameters["reward_remaining_hv_floor"]),
        reward_clip=float(parameters["reward_clip"]),
    )
    commitment = CommitmentConfig(
        overlap_threshold=float(parameters["commitment_overlap_threshold"]),
        hvc_ratio_threshold=float(parameters["commitment_hvc_ratio_threshold"]),
        hv_gain_tolerance=float(parameters["commitment_hv_gain_tolerance"]),
        redundant_consecutive_rounds=int(
            parameters["commitment_redundant_consecutive_rounds"]
        ),
    )
    stopper = DeterministicStopper(
        StopConfig(
            max_rounds=int(parameters["max_round"]),
            min_rounds=int(parameters["stop_min_rounds"]),
            patience=int(parameters["stop_patience"]),
            hvc_ratio_threshold=float(parameters["stop_hvc_ratio_threshold"]),
            valid_gain_tolerance=float(parameters["stop_valid_gain_tolerance"]),
        )
    )
    selector_kwargs = {
        "lambda_risk": float(parameters["lambda_risk"]),
        "lambda_diversity": float(parameters["lambda_diversity"]),
        "diagnostic_top_l": int(parameters["diagnostic_top_l"]),
        "store_candidate_arrays": bool(parameters["store_candidate_arrays"]),
        "exploration_fraction": float(parameters["selector_exploration_fraction"]),
        "rank_scope": str(parameters["selector_rank_scope"]),
    }
    return {
        "controller": controller,
        "reward": reward,
        "commitment": commitment,
        "stopper": stopper,
        "selector_kwargs": selector_kwargs,
    }


def run_intimers(
    bundle: FrozenCoverageBundle,
    parameters: Mapping[str, Any],
    output_dir: Path,
    *,
    seed: int,
    mode: str,
    rule_limit: int | None = None,
    igd_reference: Sequence[Sequence[float]] | None = None,
) -> Mapping[str, Any]:
    """Run one InTimeRS dataset/trial cell and return a JSON-safe record."""

    if mode not in {"paper", "smoke"}:
        raise ValueError("mode must be 'paper' or 'smoke'")
    destination = Path(output_dir).expanduser().resolve()
    result_path = destination / "result.json"
    if result_path.exists() or (destination / "front_artifacts").exists():
        raise FileExistsError(f"refusing to overwrite an existing run: {destination}")
    destination.mkdir(parents=True, exist_ok=True)

    n_rules = len(bundle.rule_ids)
    if rule_limit is not None:
        if rule_limit <= 1 or rule_limit > n_rules:
            raise ValueError("rule_limit must lie in [2, bundled rule count]")
        n_rules = int(rule_limit)
    rule_ids = bundle.rule_ids[:n_rules]
    train_rule_coverages = bundle.coverages["train"][:n_rules]
    validation_rule_coverages = bundle.coverages["validation"][:n_rules]
    test_rule_coverages = bundle.coverages["test"][:n_rules]
    train_positives = bundle.positive_indices["train"]
    validation_positives = bundle.positive_indices["validation"]
    test_positives = bundle.positive_indices["test"]

    singletons, aligned_coverages = init_singletons(
        train_rule_coverages,
        validation_rule_coverages,
        train_positives,
    )
    runtime = _runtime_objects(parameters, seed=seed)
    run_spec = {
        "schema": "intimers-run-spec-v1",
        "method": "InTimeRS",
        "dataset": bundle.dataset,
        "trial": bundle.trial,
        "mode": mode,
        "seed": int(seed),
        "bundle_sha256": sha256_file(bundle.path),
        "effective_rule_count": n_rules,
        "parameters": dict(parameters),
    }
    run_spec_sha256 = _canonical_hash(run_spec)
    source_files = bundle.metadata.get("source_files", {})
    recorder = CheckpointFrontRecorder(
        FrontRecorderConfig(
            run_dir=destination / "front_artifacts",
            run_id=f"intimers-{bundle.dataset}-trial-{bundle.trial:02d}-{mode}",
            method_id="InTimeRS",
            backend_method_id="InTimeRS",
            dataset_id=bundle.dataset,
            trial_id=bundle.trial,
            train_size=bundle.split_sizes["train"],
            validation_size=bundle.split_sizes["validation"],
            effective_rule_pool_sha256=effective_rule_pool_sha256(rule_ids),
            run_spec_sha256=run_spec_sha256,
            rule_artifact_sha256=str(source_files.get("rules", {}).get("sha256", "")),
            train_split_sha256=str(source_files.get("train", {}).get("sha256", "")),
            validation_split_sha256=str(
                source_files.get("validation", {}).get("sha256", "")
            ),
            evaluation_budget=int(parameters["max_evaluations"]),
            checkpoint_fractions=tuple(
                float(value) for value in parameters["front_checkpoint_fractions"]
            ),
        ),
        train_positive_indices=train_positives,
        validation_positive_indices=validation_positives,
        rule_ids=rule_ids,
        resume=False,
        fsync_each_event=False,
    )

    adapter = InTimeRSSearchAdapter(
        singletons,
        aligned_coverages,
        train_positives,
        validation_positives,
        max_round=int(parameters["max_round"]),
        n_process=1,
        search_primitives=SearchPrimitives(
            pareto_solutions=pareto_solutions,
            gen_next_solutions=gen_next_solutions,
        ),
        max_evaluations=int(parameters["max_evaluations"]),
        max_ruleset_size=int(parameters["max_ruleset_size"]),
        candidate_overlap_max_pairs=int(parameters["candidate_overlap_max_pairs"]),
        candidate_overlap_seed=int(parameters["candidate_overlap_seed"]),
        context_remaining_hv_floor=float(parameters["context_remaining_hv_floor"]),
        round_proposal_limit=parameters.get("round_proposal_limit"),
        proposal_quality_fraction=float(parameters["proposal_quality_fraction"]),
        proposal_diversity_fraction=float(parameters["proposal_diversity_fraction"]),
        proposal_scalarizations=parameters.get("proposal_scalarizations"),
        track_validation_archive=False,
        track_validation_grid_archive=False,
        front_recorder=recorder,
    )

    tracemalloc.start()
    started = time.perf_counter()
    search_result = adapter.run(
        controller=runtime["controller"],
        selector_fn=select_quality_first_parents,
        selector_kwargs=runtime["selector_kwargs"],
        reward_config=runtime["reward"],
        commitment_config=runtime["commitment"],
        stopper=runtime["stopper"],
        action_neighborhood_radius=int(parameters["action_neighborhood_radius"]),
        action_neighborhood_unrestricted_decisions=int(
            parameters["action_neighborhood_unrestricted_decisions"]
        ),
    )
    elapsed = float(time.perf_counter() - started)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    recorder_artifacts = recorder.finalize()
    snapshots = read_npz_snapshots(Path(recorder_artifacts["front_checkpoints"]))
    selection = select_earliest_max_validation_checkpoint(
        snapshots, effective_rule_count=n_rules
    )
    selected_solutions = np.asarray(
        selection["train_archive_solutions"], dtype=float
    )
    selected_coverages = _solution_coverages(
        selected_solutions,
        train_rule_coverages,
        validation_rule_coverages,
    )
    final_front = build_final_front_artifacts(
        selected_solutions,
        selected_coverages,
        validation_positives,
        rule_ids,
        dict(zip(rule_ids, test_rule_coverages)),
        test_positives,
        train_pos_indices=train_positives,
        split_sizes=bundle.split_sizes,
    )
    test_front = final_front["pareto_fronts"]["test"]["coordinates"]
    test_hv = float(hypervolume_2d(np.asarray(test_front, dtype=float)))
    transitions = tuple(search_result.transitions)
    unique_evaluations = int(
        sum(
            int(transition["expansion"]["unique_evaluations"])
            for transition in transitions
        )
    )
    number_of_evaluations = int(
        sum(
            int(
                transition["expansion"]["metadata"].get(
                    "generated_child_count",
                    transition["expansion"]["unique_evaluations"],
                )
            )
            for transition in transitions
        )
    )
    result = {
        "schema": "intimers-result-v1",
        "method": "InTimeRS",
        "dataset": bundle.dataset,
        "trial": bundle.trial,
        "mode": mode,
        "seed": int(seed),
        "run_spec_sha256": run_spec_sha256,
        "input_bundle": {
            "path": str(bundle.path.name),
            "sha256": sha256_file(bundle.path),
            "data_version": bundle.metadata.get("data_version"),
            "effective_rule_count": n_rules,
        },
        "test_hv": test_hv,
        "test_igd_plus_common_reference": (
            None if igd_reference is None else igd_plus(igd_reference, test_front)
        ),
        "average_rule_count": _test_rule_count(final_front),
        "train_front_average_rule_count": _train_rule_count(final_front),
        "number_of_evaluations": number_of_evaluations,
        "unique_evaluations": unique_evaluations,
        "rounds_used": len(transitions),
        "stop_reason": search_result.stop_reason,
        "selected_checkpoint": {
            key: _json_safe(value)
            for key, value in selection.items()
            if key
            in {
                "checkpoint_position",
                "source_event_index",
                "validation_hv",
                "validation_hv_exact_numerator",
                "validation_hv_exact_denominator",
                "train_archive_member_count",
            }
        },
        "test_front_coordinates": test_front,
        "controller_action_trace": list(runtime["controller"].action_trace),
        "controller_reward_trace": list(runtime["controller"].reward_trace),
        "wall_seconds": elapsed,
        "peak_traced_python_memory_mib": float(peak_bytes / (1024 * 1024)),
        "parameters": dict(parameters),
    }
    result_path.write_text(
        json.dumps(_json_safe(result), ensure_ascii=False, sort_keys=True, indent=2)
        + "\n",
        encoding="utf-8",
    )
    return _json_safe(result)


__all__ = ["igd_plus", "run_intimers"]
