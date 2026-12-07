"""Paired synthetic evaluation for the direct proper-score Router."""

from __future__ import annotations
from typing import Any
import numpy as np
import torch
from tabcon.models.epihead import TabPFNEpiRegressor
from tabcon.data.stream import GeneralDifficultyStream
from tabcon.models.residual import difficulty_from_target
from tabcon.training.constraints import difficulty_bucket
from tabcon.models.router import (
    mixture_logits,
    DirectProperScoreTaskRouter,
    direct_router_inputs,
    router_forward_inputs,
)
from tabcon.models.specialists import (
    calibration_bucket,
    distribution_metrics_z,
    materialize_episode,
    source_calibration_profile,
)
from tabcon.training.experts import task_distributions

METRIC_NAMES = (
    "nll_z",
    "crps_z",
    "wis_z",
    "coverage_50",
    "coverage_80",
    "coverage_90",
    "coverage_95",
    "length_95_z",
    "interval_score_95_z",
)


def _size_level(value: int, lower: float, upper: float) -> str:
    if value <= lower:
        return "low"
    if value >= upper:
        return "high"
    return "middle"


def size_bucket(n_context: int, n_features: int, size_profile: dict[str, Any]) -> str:
    context = _size_level(
        n_context,
        float(size_profile["context_q33"]),
        float(size_profile["context_q67"]),
    )
    features = _size_level(
        n_features,
        float(size_profile["feature_q33"]),
        float(size_profile["feature_q67"]),
    )
    return f"{context}:{features}"


def _aggregate_rows(
    rows: list[dict[str, Any]], systems: tuple[str, ...]
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "systems": {},
        "buckets": {},
        "source_families": {},
        "size_buckets": {},
        "difficulty_buckets": {},
    }
    for system in systems:
        selected = [row for row in rows if row["system"] == system]
        summary["systems"][system] = {
            name: float(np.mean([row[name] for row in selected]))
            for name in METRIC_NAMES
        }
    group_specs = (
        ("buckets", "source_calibration_bucket"),
        ("source_families", "source_family"),
        ("size_buckets", "size_bucket"),
        ("difficulty_buckets", "oracle_difficulty_bucket"),
    )
    for destination, key in group_specs:
        groups = sorted({str(row[key]) for row in rows})
        for group in groups:
            summary[destination][group] = {}
            for system in systems:
                selected = [
                    row
                    for row in rows
                    if row["system"] == system and str(row[key]) == group
                ]
                if not selected:
                    continue
                summary[destination][group][system] = {
                    "tasks": len(selected),
                    "wis_z": float(np.mean([row["wis_z"] for row in selected])),
                    "nll_z": float(np.mean([row["nll_z"] for row in selected])),
                    "crps_z": float(np.mean([row["crps_z"] for row in selected])),
                    "coverage_95": float(
                        np.mean([row["coverage_95"] for row in selected])
                    ),
                    "length_95_z": float(
                        np.mean([row["length_95_z"] for row in selected])
                    ),
                }
    return summary


@torch.no_grad()
def evaluate_direct_router(
    *,
    model: TabPFNEpiRegressor,
    source_head: torch.nn.Module,
    shrink_head: torch.nn.Module,
    expand_head: torch.nn.Module,
    router: DirectProperScoreTaskRouter,
    stream: GeneralDifficultyStream,
    tasks: int,
    seed: int,
    assignment_profile: dict[str, Any],
    size_profile: dict[str, Any],
    difficulty_calibration: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if tasks < 1:
        raise ValueError("Evaluation needs at least one task.")
    direct_systems = ["direct_router"]
    systems = ["source", "shrink", "expand", *direct_systems]
    systems.append("oracle_choice")
    system_tuple = tuple(systems)
    rows: list[dict[str, Any]] = []
    router.eval()
    for task_index in range(1, tasks + 1):
        generated = stream.sample(task_index)
        frozen = materialize_episode(
            model, generated.batch, estimator_seed=seed + 1000003 * task_index
        )
        criterion = model.base_regressor.znorm_space_bardist_
        logits = task_distributions(
            frozen=frozen,
            source_head=source_head,
            shrink_head=shrink_head,
            expand_head=expand_head,
        )
        expert_tuple = tuple((logits[name] for name in router.expert_names))
        inputs = direct_router_inputs(frozen)
        full_route = router(
            **router_forward_inputs(router, inputs)
        )
        logits["direct_router"] = mixture_logits(expert_tuple, full_route["weights"])
        metrics = {
            name: distribution_metrics_z(value, frozen.target_residual, criterion)
            for name, value in logits.items()
            if name in system_tuple and name != "oracle_choice"
        }
        selected = min(router.expert_names, key=lambda name: metrics[name]["wis_z"])
        metrics["oracle_choice"] = metrics[selected]
        profile = source_calibration_profile(
            logits["source"], frozen.target_residual, criterion
        )
        difficulty = difficulty_from_target(frozen.target_residual)
        oracle_difficulty_bucket = (
            difficulty_bucket(
                float(difficulty.score.detach().item()), difficulty_calibration
            )
            if difficulty_calibration is not None
            else "unstratified"
        )
        calibration = calibration_bucket(
            profile.signed_error,
            expand_threshold=float(assignment_profile["expand_threshold"]),
            shrink_threshold=float(assignment_profile["shrink_threshold"]),
        )
        n_context = int(frozen.n_context)
        n_features = int(frozen.n_features)
        route_weights = full_route["weights"].detach().cpu().tolist()
        expert_names = router.expert_names
        weight_by_name = dict(zip(expert_names, route_weights, strict=True))
        active_experts = [
            expert_names[index]
            for index, weight in enumerate(route_weights)
            if float(weight) > 0.0
        ]
        dropped_experts = [name for name in expert_names if name not in active_experts]
        common = {
            "task_index": task_index,
            "task_seed": generated.seed,
            "source_calibration_bucket": calibration,
            "source_family": generated.source_family,
            "proposal_stratum": generated.proposal_stratum,
            "oracle_difficulty_bucket": oracle_difficulty_bucket,
            "size_bucket": size_bucket(n_context, n_features, size_profile),
            "n_context": n_context,
            "n_features": n_features,
            "n_query": int(frozen.target_residual.numel()),
            "oracle_selected_expert": selected,
            "router_weight_source": float(weight_by_name.get("source", 0.0)),
            "router_weight_shrink": float(weight_by_name.get("shrink", 0.0)),
            "router_weight_expand": float(weight_by_name.get("expand", 0.0)),
            "router_expert_names": "+".join(expert_names),
            "router_weight_entropy": float(full_route["weight_entropy"].item()),
            "router_active_experts": "+".join(active_experts),
            "router_dropped_expert": dropped_experts[0]
            if len(dropped_experts) == 1
            else "none",
            **difficulty.as_dict(),
            **profile.as_dict(),
        }
        for system in system_tuple:
            rows.append({**common, "system": system, **metrics[system]})
    summary = _aggregate_rows(rows, system_tuple)
    summary.update(
        {
            "tasks": tasks,
            "fixed_validation_seed": seed,
            "systems_order": list(system_tuple),
            "router_expert_names": list(router.expert_names),
            "source_is_selectable": "source" in router.expert_names,
        }
    )
    direct_rows = [row for row in rows if row["system"] == "direct_router"]
    for name in ("source", "shrink", "expand"):
        values = np.asarray(
            [row[f"router_weight_{name}"] for row in direct_rows], dtype=float
        )
        summary[f"router_weight_{name}_mean"] = float(values.mean())
        summary[f"router_weight_{name}_std"] = float(values.std())
    summary["router_weight_entropy_mean"] = float(
        np.mean([row["router_weight_entropy"] for row in direct_rows])
    )
    pair_counts: dict[str, int] = {}
    dropped_counts: dict[str, int] = {}
    for row in direct_rows:
        pair = str(row["router_active_experts"])
        dropped = str(row["router_dropped_expert"])
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
        dropped_counts[dropped] = dropped_counts.get(dropped, 0) + 1
    summary["router_active_pair_counts"] = pair_counts
    summary["router_dropped_expert_counts"] = dropped_counts
    if all(("+" not in str(row["router_active_experts"]) for row in direct_rows)):
        summary["router_oracle_selection_accuracy"] = float(
            np.mean(
                [
                    str(row["router_active_experts"])
                    == str(row["oracle_selected_expert"])
                    for row in direct_rows
                ]
            )
        )
        confusion: dict[str, int] = {}
        for row in direct_rows:
            key = f"oracle={row['oracle_selected_expert']}|router={row['router_active_experts']}"
            confusion[key] = confusion.get(key, 0) + 1
        summary["router_oracle_selection_confusion"] = confusion
    source_wis = summary["systems"]["source"]["wis_z"]
    oracle_wis = summary["systems"]["oracle_choice"]["wis_z"]
    direct_wis = summary["systems"]["direct_router"]["wis_z"]
    possible_gain = max(source_wis - oracle_wis, 1e-12)
    summary["oracle_choice_wis_improvement_vs_source"] = float(
        (source_wis - oracle_wis) / max(source_wis, 1e-12)
    )
    summary["router_wis_improvement_vs_source"] = float(
        (source_wis - direct_wis) / max(source_wis, 1e-12)
    )
    summary["router_oracle_gain_recovery"] = float(
        (source_wis - direct_wis) / possible_gain
    )
    calibration_error = sum(
        (
            abs(summary["systems"]["direct_router"][f"coverage_{suffix}"] - nominal)
            for suffix, nominal in ((50, 0.5), (80, 0.8), (90, 0.9), (95, 0.95))
        )
    )
    summary["selection_score"] = float(direct_wis + 0.05 * calibration_error)
    return (summary, rows)


__all__ = ["evaluate_direct_router", "size_bucket"]
