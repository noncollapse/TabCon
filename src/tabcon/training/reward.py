"""Hierarchical coverage and task-tail CVaR objective for a Top-2 Router."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch

from tabcon.models.residual import COVERAGES
from tabcon.training.constraints import (
    ActionIntervalMetrics,
    PrimalDualIntervalController,
    SCOPES,
)


METHOD = "top2_hierarchical_coverage_cvar_router_v1"


def _normalized(values: Sequence[float]) -> torch.Tensor:
    tensor = torch.as_tensor(values, dtype=torch.float32)
    if tensor.ndim != 1 or tensor.numel() != len(COVERAGES):
        raise ValueError("Level weights must align with COVERAGES.")
    if not torch.isfinite(tensor).all() or (tensor < 0).any() or tensor.sum() <= 0:
        raise ValueError("Level weights must be finite, nonnegative, and nonzero.")
    return tensor / tensor.sum()


def empirical_upper_cvar(values: Sequence[float], alpha: float) -> float:
    """Mean of the worst (1-alpha) fraction, including at least one value."""

    if not 0.0 <= float(alpha) < 1.0:
        raise ValueError("CVaR alpha must lie in [0, 1).")
    finite = sorted(
        (float(value) for value in values if math.isfinite(float(value))), reverse=True
    )
    if not finite:
        return math.nan
    count = max(1, int(math.ceil((1.0 - float(alpha)) * len(finite))))
    return float(sum(finite[:count]) / count)


class HierarchicalCoverageCVaRController:
    """Augment mean constraints with task-tail risk and selective widening."""

    def __init__(
        self,
        *,
        coverage_tolerances: Sequence[float],
        tail_tolerances: Sequence[float],
        length_weights: Sequence[float],
        dual_learning_rate: float,
        ema_decay: float,
        dual_max: float,
        initial_dual: float,
        wis_weight: float,
        no_regret_tolerance: float,
        cvar_alpha: float,
        cvar_weight: float,
        cvar_threshold_learning_rate: float,
        initial_cvar_threshold: float,
        ordinary_widening_weight: float,
        ordinary_length_budgets: Sequence[float],
    ) -> None:
        if not 0.0 <= float(cvar_alpha) < 1.0:
            raise ValueError("cvar_alpha must lie in [0, 1).")
        if cvar_weight < 0 or cvar_threshold_learning_rate <= 0:
            raise ValueError("Invalid CVaR optimization settings.")
        if not 0.0 <= initial_cvar_threshold <= 1.0:
            raise ValueError("initial_cvar_threshold must lie in [0, 1].")
        if ordinary_widening_weight < 0:
            raise ValueError("ordinary_widening_weight must be nonnegative.")
        if len(ordinary_length_budgets) != 3 or any(
            not math.isfinite(float(value)) or float(value) < 0
            for value in ordinary_length_budgets
        ):
            raise ValueError("Expected nonnegative low,middle,high length budgets.")
        self.base = PrimalDualIntervalController(
            coverage_tolerances=coverage_tolerances,
            tail_tolerances=tail_tolerances,
            dual_learning_rate=dual_learning_rate,
            ema_decay=ema_decay,
            dual_max=dual_max,
            initial_dual=initial_dual,
            wis_weight=wis_weight,
            no_regret_tolerance=no_regret_tolerance,
        )
        self.coverage_tolerances = tuple(float(value) for value in coverage_tolerances)
        self.level_weights = _normalized(length_weights)
        self.cvar_alpha = float(cvar_alpha)
        self.cvar_weight = float(cvar_weight)
        self.cvar_threshold_learning_rate = float(cvar_threshold_learning_rate)
        self.initial_cvar_threshold = float(initial_cvar_threshold)
        self.ordinary_widening_weight = float(ordinary_widening_weight)
        self.ordinary_length_budgets = {
            name: float(value)
            for name, value in zip(
                ("low", "middle", "high"), ordinary_length_budgets, strict=True
            )
        }
        self.cvar_eta = {
            scope: [self.initial_cvar_threshold] * len(COVERAGES) for scope in SCOPES
        }
        self.cvar_ema: dict[str, list[float] | None] = {scope: None for scope in SCOPES}

    def _deficit(self, metrics: ActionIntervalMetrics) -> torch.Tensor:
        nominal = torch.as_tensor(
            COVERAGES, device=metrics.coverage.device, dtype=metrics.coverage.dtype
        )
        tolerance = torch.as_tensor(
            self.coverage_tolerances,
            device=metrics.coverage.device,
            dtype=metrics.coverage.dtype,
        )
        return (nominal - tolerance - metrics.coverage).clamp_min(0.0)

    def _cvar_surrogate(self, deficits: torch.Tensor, scope: str) -> torch.Tensor:
        eta = torch.as_tensor(
            self.cvar_eta[scope], device=deficits.device, dtype=deficits.dtype
        )
        return eta + (deficits - eta).clamp_min(0.0) / (1.0 - self.cvar_alpha)

    def _selective_widening(
        self,
        metrics: ActionIntervalMetrics,
        source: ActionIntervalMetrics,
        *,
        bucket: str,
    ) -> torch.Tensor:
        device = metrics.length.device
        dtype = metrics.length.dtype
        level_weights = self.level_weights.to(device=device, dtype=dtype)
        length_ratio = metrics.length / source.length[0].clamp_min(1e-8)
        weighted_ratio = (length_ratio * level_weights.unsqueeze(0)).sum(dim=-1)
        deficits = self._deficit(metrics)
        tolerance = torch.as_tensor(
            self.coverage_tolerances, device=device, dtype=dtype
        ).clamp_min(1e-4)
        urgency = (
            ((deficits / tolerance.unsqueeze(0)) * level_weights.unsqueeze(0))
            .sum(dim=-1)
            .clamp(0.0, 1.0)
        )
        budget = self.ordinary_length_budgets[bucket]
        return (weighted_ratio - 1.0 - budget).clamp_min(0.0) * (1.0 - urgency)

    def reward(
        self,
        metrics: ActionIntervalMetrics,
        source: ActionIntervalMetrics,
        *,
        bucket: str,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        reward, components = self.base.reward(metrics, source, bucket=bucket)
        deficits = self._deficit(metrics)
        level_weights = self.level_weights.to(
            device=deficits.device, dtype=deficits.dtype
        )
        global_cvar = (
            self._cvar_surrogate(deficits, "global") * level_weights.unsqueeze(0)
        ).sum(dim=-1)
        bucket_cvar = (
            self._cvar_surrogate(deficits, bucket) * level_weights.unsqueeze(0)
        ).sum(dim=-1)
        cvar_penalty = 0.5 * (global_cvar + bucket_cvar)
        widening_penalty = self._selective_widening(metrics, source, bucket=bucket)
        reward = (
            reward
            - self.cvar_weight * cvar_penalty
            - self.ordinary_widening_weight * widening_penalty
        )
        if not torch.isfinite(reward).all():
            raise FloatingPointError("Hierarchical CVaR reward contains NaN/Inf.")
        components.update(
            {
                "cvar_undercoverage_penalty_mean": float(cvar_penalty.mean().item()),
                "ordinary_widening_penalty_mean": float(widening_penalty.mean().item()),
                "hierarchical_reward_mean": float(reward.mean().item()),
            }
        )
        return reward, components

    def _observe_cvar(
        self, scope: str, metrics: ActionIntervalMetrics
    ) -> dict[str, Any]:
        deficits = self._deficit(metrics)[0].detach().cpu().tolist()
        old_eta = list(self.cvar_eta[scope])
        new_eta: list[float] = []
        cvar_values: list[float] = []
        for deficit, eta in zip(deficits, old_eta, strict=True):
            exceedance = 1.0 if float(deficit) > float(eta) else 0.0
            gradient = 1.0 - exceedance / (1.0 - self.cvar_alpha)
            updated = min(
                1.0,
                max(
                    0.0,
                    float(eta) - self.cvar_threshold_learning_rate * gradient,
                ),
            )
            new_eta.append(updated)
            cvar_values.append(
                float(eta)
                + max(0.0, float(deficit) - float(eta)) / (1.0 - self.cvar_alpha)
            )
        self.cvar_eta[scope] = new_eta
        previous = self.cvar_ema[scope]
        if previous is None:
            averaged = cvar_values
        else:
            decay = self.base.ema_decay
            averaged = [
                decay * float(old) + (1.0 - decay) * float(new)
                for old, new in zip(previous, cvar_values, strict=True)
            ]
        self.cvar_ema[scope] = averaged
        return {
            "coverage_deficit": deficits,
            "eta_before": old_eta,
            "eta_after": new_eta,
            "cvar_ema": averaged,
        }

    def observe(
        self,
        metrics: ActionIntervalMetrics,
        source: ActionIntervalMetrics,
        *,
        bucket: str,
    ) -> dict[str, Any]:
        base_observation = self.base.observe(metrics, source, bucket=bucket)
        return {
            "mean_constraints": base_observation,
            "cvar": {
                "global": self._observe_cvar("global", metrics),
                bucket: self._observe_cvar(bucket, metrics),
            },
        }

    def state_dict(self) -> dict[str, Any]:
        base = self.base.state_dict()
        return {
            "controller": METHOD,
            "base": base,
            "duals": base["duals"],
            "ema": base["ema"],
            "coverage_tolerances": list(self.coverage_tolerances),
            "length_weights": self.level_weights.tolist(),
            "cvar_alpha": self.cvar_alpha,
            "cvar_weight": self.cvar_weight,
            "cvar_threshold_learning_rate": self.cvar_threshold_learning_rate,
            "initial_cvar_threshold": self.initial_cvar_threshold,
            "ordinary_widening_weight": self.ordinary_widening_weight,
            "ordinary_length_budgets": self.ordinary_length_budgets,
            "cvar_eta": self.cvar_eta,
            "cvar_ema": self.cvar_ema,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        invariants = (
            "coverage_tolerances",
            "length_weights",
            "cvar_alpha",
            "cvar_weight",
            "cvar_threshold_learning_rate",
            "initial_cvar_threshold",
            "ordinary_widening_weight",
            "ordinary_length_budgets",
        )
        current = self.state_dict()
        if any(current[name] != state[name] for name in invariants):
            raise RuntimeError("Hierarchical CVaR controller changed on resume.")
        self.base.load_state_dict(state["base"])
        self.cvar_eta = {
            scope: [float(value) for value in state["cvar_eta"][scope]]
            for scope in SCOPES
        }
        self.cvar_ema = {
            scope: (
                None
                if state["cvar_ema"][scope] is None
                else [float(value) for value in state["cvar_ema"][scope]]
            )
            for scope in SCOPES
        }


def validation_diagnostics(
    summary: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    *,
    coverage_tolerances: Sequence[float],
    no_regret_tolerance: float,
    cvar_alpha: float,
    ordinary_length_budgets: Sequence[float],
) -> tuple[tuple[float, ...], dict[str, Any]]:
    """Select feasible checkpoints by mean coverage, CVaR, then sharpness."""

    system = summary["systems"]["direct_router"]
    source = summary["systems"]["source"]
    mean_violation = 0.0
    for nominal, tolerance in zip(COVERAGES, coverage_tolerances, strict=True):
        name = int(round(100 * float(nominal)))
        observed = float(system[f"coverage_{name}"])
        mean_violation += max(0.0, float(nominal) - float(tolerance) - observed)
        mean_violation += max(0.0, observed - float(nominal) - float(tolerance))
    relative_wis_regret = (float(system["wis_z"]) - float(source["wis_z"])) / max(
        abs(float(source["wis_z"])), 1e-8
    )
    mean_violation += max(0.0, relative_wis_regret - float(no_regret_tolerance))

    bucket_violation = 0.0
    ordinary_widening = 0.0
    budgets = {
        name: float(value)
        for name, value in zip(
            ("low", "middle", "high"), ordinary_length_budgets, strict=True
        )
    }
    for bucket, systems in summary.get("difficulty_buckets", {}).items():
        direct = systems.get("direct_router", {})
        baseline = systems.get("source", {})
        if not direct or not baseline:
            continue
        observed = float(direct["coverage_95"])
        tolerance = float(coverage_tolerances[-1])
        bucket_violation += max(0.0, 0.95 - tolerance - observed)
        bucket_violation += max(0.0, observed - 0.95 - tolerance)
        ratio = float(direct["length_95_z"]) / max(
            abs(float(baseline["length_95_z"])), 1e-8
        )
        ordinary_widening += max(0.0, ratio - 1.0 - budgets[str(bucket)])

    deficits: dict[str, dict[str, list[float]]] = {
        scope: {str(int(round(level * 100))): [] for level in COVERAGES}
        for scope in SCOPES
    }
    for row in rows:
        if str(row.get("system")) != "direct_router":
            continue
        bucket = str(row.get("oracle_difficulty_bucket", "middle"))
        for nominal, tolerance in zip(COVERAGES, coverage_tolerances, strict=True):
            name = str(int(round(100 * float(nominal))))
            deficit = max(
                0.0,
                float(nominal) - float(tolerance) - float(row[f"coverage_{name}"]),
            )
            deficits["global"][name].append(deficit)
            if bucket in {"low", "middle", "high"}:
                deficits[bucket][name].append(deficit)
    cvar = {
        scope: {
            name: empirical_upper_cvar(values, cvar_alpha)
            for name, values in by_level.items()
        }
        for scope, by_level in deficits.items()
    }
    finite_cvar = [
        value
        for by_level in cvar.values()
        for value in by_level.values()
        if math.isfinite(value)
    ]
    worst_cvar = max(finite_cvar, default=math.inf)
    total_violation = mean_violation + bucket_violation
    feasible = 0.0 if total_violation <= 1e-12 else 1.0
    key = (
        feasible,
        float(total_violation),
        float(worst_cvar),
        float(ordinary_widening),
        float(system["length_95_z"]),
        float(system["wis_z"]),
    )
    return key, {
        "selection_key": list(key),
        "feasible": feasible == 0.0,
        "mean_constraint_violation": float(mean_violation),
        "bucket_constraint_violation": float(bucket_violation),
        "worst_undercoverage_cvar": float(worst_cvar),
        "ordinary_widening_violation": float(ordinary_widening),
        "undercoverage_cvar": cvar,
    }


__all__ = [
    "HierarchicalCoverageCVaRController",
    "METHOD",
    "empirical_upper_cvar",
    "validation_diagnostics",
]
