"""Coverage and tail constraints used by the final hierarchical CVaR reward."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from tabpfn.architectures.base.bar_distribution import BarDistribution

from tabcon.models.residual import COVERAGES
from tabcon.training.policy import wis_per_action


METHOD = "coverage_constrained_continuous_simplex_router_v2"
SCOPES = ("global", "low", "middle", "high")


@dataclass(frozen=True)
class ActionIntervalMetrics:
    """Per-action interval metrics in the common residual-z coordinate."""

    wis: torch.Tensor
    coverage: torch.Tensor
    length: torch.Tensor
    lower_miss: torch.Tensor
    upper_miss: torch.Tensor
    weighted_length: torch.Tensor

    @property
    def actions(self) -> int:
        return int(self.wis.shape[0])

    def row(self, index: int) -> "ActionIntervalMetrics":
        selection = slice(index, index + 1)
        return ActionIntervalMetrics(
            wis=self.wis[selection],
            coverage=self.coverage[selection],
            length=self.length[selection],
            lower_miss=self.lower_miss[selection],
            upper_miss=self.upper_miss[selection],
            weighted_length=self.weighted_length[selection],
        )


@torch.no_grad()
def interval_metrics_per_action(
    logits: torch.Tensor,
    target: torch.Tensor,
    criterion: BarDistribution,
    *,
    length_weights: Sequence[float],
) -> ActionIntervalMetrics:
    """Compute exact multi-level coverage, tails, length, and WIS per action."""

    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
    if logits.ndim != 3:
        raise ValueError("logits must have shape (actions, queries, bars).")
    if target.ndim != 1 or target.shape[0] != logits.shape[1]:
        raise ValueError("target must align with the query dimension.")
    if len(length_weights) != len(COVERAGES):
        raise ValueError("length_weights must align with COVERAGES.")
    target_2d = target.float().unsqueeze(0)
    coverages: list[torch.Tensor] = []
    lengths: list[torch.Tensor] = []
    lower_misses: list[torch.Tensor] = []
    upper_misses: list[torch.Tensor] = []
    for nominal in COVERAGES:
        alpha = 1.0 - float(nominal)
        lower = criterion.icdf(logits, alpha / 2.0)
        upper = criterion.icdf(logits, 1.0 - alpha / 2.0)
        coverages.append(
            ((target_2d >= lower) & (target_2d <= upper)).float().mean(dim=-1)
        )
        lengths.append((upper - lower).mean(dim=-1))
        lower_misses.append((target_2d < lower).float().mean(dim=-1))
        upper_misses.append((target_2d > upper).float().mean(dim=-1))
    coverage = torch.stack(coverages, dim=-1)
    length = torch.stack(lengths, dim=-1)
    lower_miss = torch.stack(lower_misses, dim=-1)
    upper_miss = torch.stack(upper_misses, dim=-1)
    weights = torch.as_tensor(
        length_weights,
        device=length.device,
        dtype=length.dtype,
    )
    if not torch.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("length_weights must be finite, nonnegative, and nonzero.")
    weights = weights / weights.sum()
    metrics = ActionIntervalMetrics(
        wis=wis_per_action(logits, target, criterion),
        coverage=coverage,
        length=length,
        lower_miss=lower_miss,
        upper_miss=upper_miss,
        weighted_length=(length * weights.unsqueeze(0)).sum(dim=-1),
    )
    tensors = (
        metrics.wis,
        metrics.coverage,
        metrics.length,
        metrics.lower_miss,
        metrics.upper_miss,
        metrics.weighted_length,
    )
    if not all(torch.isfinite(value).all() for value in tensors):
        raise FloatingPointError("Interval metrics contain NaN/Inf.")
    return metrics


def difficulty_bucket(score: float, calibration: Mapping[str, Any]) -> str:
    """Assign an oracle-error stratum without using generator-family labels."""

    quantiles = calibration.get("score_quantiles", {})
    lower = float(quantiles["q25"])
    upper = float(quantiles["q75"])
    if lower >= upper:
        raise ValueError("Difficulty calibration q25 must be below q75.")
    if float(score) <= lower:
        return "low"
    if float(score) >= upper:
        return "high"
    return "middle"


class PrimalDualIntervalController:
    """Track global/stratified constraints and produce action rewards."""

    def __init__(
        self,
        *,
        coverage_tolerances: Sequence[float],
        tail_tolerances: Sequence[float],
        dual_learning_rate: float,
        ema_decay: float,
        dual_max: float,
        initial_dual: float,
        wis_weight: float,
        no_regret_tolerance: float,
    ) -> None:
        levels = len(COVERAGES)
        if len(coverage_tolerances) != levels or len(tail_tolerances) != levels:
            raise ValueError("Constraint tolerances must align with COVERAGES.")
        if any(value < 0 for value in (*coverage_tolerances, *tail_tolerances)):
            raise ValueError("Constraint tolerances must be nonnegative.")
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError("ema_decay must lie in [0, 1).")
        if dual_learning_rate <= 0 or dual_max <= 0 or initial_dual < 0:
            raise ValueError("Invalid dual optimization settings.")
        if wis_weight < 0 or no_regret_tolerance < 0:
            raise ValueError("WIS weight and no-regret tolerance must be nonnegative.")
        self.coverage_tolerances = tuple(float(value) for value in coverage_tolerances)
        self.tail_tolerances = tuple(float(value) for value in tail_tolerances)
        self.dual_learning_rate = float(dual_learning_rate)
        self.ema_decay = float(ema_decay)
        self.dual_max = float(dual_max)
        self.wis_weight = float(wis_weight)
        self.no_regret_tolerance = float(no_regret_tolerance)
        self.steps = {scope: 0 for scope in SCOPES}
        self.duals = {
            scope: {
                "coverage_under": [float(initial_dual)] * levels,
                "coverage_over": [float(initial_dual)] * levels,
                "lower_tail": [float(initial_dual)] * levels,
                "upper_tail": [float(initial_dual)] * levels,
                "source_regret": float(initial_dual),
            }
            for scope in SCOPES
        }
        self.ema: dict[str, dict[str, Any] | None] = {scope: None for scope in SCOPES}

    def _scope_reward(
        self,
        metrics: ActionIntervalMetrics,
        source: ActionIntervalMetrics,
        scope: str,
    ) -> torch.Tensor:
        dual = self.duals[scope]
        device = metrics.wis.device
        dtype = metrics.wis.dtype
        nominal = torch.as_tensor(COVERAGES, device=device, dtype=dtype)
        coverage_tolerance = torch.as_tensor(
            self.coverage_tolerances, device=device, dtype=dtype
        )
        tail_tolerance = torch.as_tensor(
            self.tail_tolerances, device=device, dtype=dtype
        )
        tail_target = (1.0 - nominal) / 2.0
        under = nominal - coverage_tolerance - metrics.coverage
        over = metrics.coverage - nominal - coverage_tolerance
        lower_tail = metrics.lower_miss - tail_target - tail_tolerance
        upper_tail = metrics.upper_miss - tail_target - tail_tolerance
        source_denominator = source.wis[0].abs().clamp_min(1e-8)
        regret = (
            metrics.wis - source.wis[0]
        ) / source_denominator - self.no_regret_tolerance
        penalty = (
            under * torch.as_tensor(dual["coverage_under"], device=device, dtype=dtype)
        ).sum(dim=-1)
        penalty = penalty + (
            over * torch.as_tensor(dual["coverage_over"], device=device, dtype=dtype)
        ).sum(dim=-1)
        penalty = penalty + (
            lower_tail * torch.as_tensor(dual["lower_tail"], device=device, dtype=dtype)
        ).sum(dim=-1)
        penalty = penalty + (
            upper_tail * torch.as_tensor(dual["upper_tail"], device=device, dtype=dtype)
        ).sum(dim=-1)
        return penalty + float(dual["source_regret"]) * regret

    def reward(
        self,
        metrics: ActionIntervalMetrics,
        source: ActionIntervalMetrics,
        *,
        bucket: str,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if bucket not in {"low", "middle", "high"}:
            raise ValueError(f"Unknown difficulty bucket {bucket!r}.")
        source_length = source.weighted_length[0].abs().clamp_min(1e-8)
        source_wis = source.wis[0].abs().clamp_min(1e-8)
        sharpness_reward = (
            source.weighted_length[0] - metrics.weighted_length
        ) / source_length
        wis_reward = (source.wis[0] - metrics.wis) / source_wis
        reward = sharpness_reward + self.wis_weight * wis_reward
        reward = reward - self._scope_reward(metrics, source, "global")
        reward = reward - self._scope_reward(metrics, source, bucket)
        if not torch.isfinite(reward).all():
            raise FloatingPointError("Constrained reward contains NaN/Inf.")
        return reward, {
            "sharpness_reward_mean": float(sharpness_reward.mean().item()),
            "wis_reward_mean": float(wis_reward.mean().item()),
            "constrained_reward_mean": float(reward.mean().item()),
        }

    def _update_scope(
        self,
        scope: str,
        metrics: ActionIntervalMetrics,
        source: ActionIntervalMetrics,
    ) -> dict[str, Any]:
        current = {
            "coverage": metrics.coverage[0].detach().cpu().tolist(),
            "lower_miss": metrics.lower_miss[0].detach().cpu().tolist(),
            "upper_miss": metrics.upper_miss[0].detach().cpu().tolist(),
            "relative_wis_regret": float(
                (
                    (metrics.wis[0] - source.wis[0])
                    / source.wis[0].abs().clamp_min(1e-8)
                ).item()
            ),
        }
        previous = self.ema[scope]
        if previous is None:
            averaged = current
        else:
            decay = self.ema_decay
            averaged = {
                "coverage": [
                    decay * float(old) + (1.0 - decay) * float(new)
                    for old, new in zip(
                        previous["coverage"], current["coverage"], strict=True
                    )
                ],
                "lower_miss": [
                    decay * float(old) + (1.0 - decay) * float(new)
                    for old, new in zip(
                        previous["lower_miss"], current["lower_miss"], strict=True
                    )
                ],
                "upper_miss": [
                    decay * float(old) + (1.0 - decay) * float(new)
                    for old, new in zip(
                        previous["upper_miss"], current["upper_miss"], strict=True
                    )
                ],
                "relative_wis_regret": (
                    decay * float(previous["relative_wis_regret"])
                    + (1.0 - decay) * float(current["relative_wis_regret"])
                ),
            }
        self.ema[scope] = averaged
        self.steps[scope] += 1
        dual = self.duals[scope]
        for index, nominal in enumerate(COVERAGES):
            tail_target = (1.0 - float(nominal)) / 2.0
            violations = {
                "coverage_under": (
                    float(nominal)
                    - self.coverage_tolerances[index]
                    - float(averaged["coverage"][index])
                ),
                "coverage_over": (
                    float(averaged["coverage"][index])
                    - float(nominal)
                    - self.coverage_tolerances[index]
                ),
                "lower_tail": (
                    float(averaged["lower_miss"][index])
                    - tail_target
                    - self.tail_tolerances[index]
                ),
                "upper_tail": (
                    float(averaged["upper_miss"][index])
                    - tail_target
                    - self.tail_tolerances[index]
                ),
            }
            for name, violation in violations.items():
                dual[name][index] = min(
                    self.dual_max,
                    max(
                        0.0,
                        float(dual[name][index])
                        + self.dual_learning_rate * float(violation),
                    ),
                )
        regret_violation = (
            float(averaged["relative_wis_regret"]) - self.no_regret_tolerance
        )
        dual["source_regret"] = min(
            self.dual_max,
            max(
                0.0,
                float(dual["source_regret"])
                + self.dual_learning_rate * regret_violation,
            ),
        )
        return averaged

    def observe(
        self,
        metrics: ActionIntervalMetrics,
        source: ActionIntervalMetrics,
        *,
        bucket: str,
    ) -> dict[str, Any]:
        if metrics.actions != 1 or source.actions != 1:
            raise ValueError("Dual updates require one deterministic action.")
        return {
            "global": self._update_scope("global", metrics, source),
            bucket: self._update_scope(bucket, metrics, source),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "coverage_tolerances": list(self.coverage_tolerances),
            "tail_tolerances": list(self.tail_tolerances),
            "dual_learning_rate": self.dual_learning_rate,
            "ema_decay": self.ema_decay,
            "dual_max": self.dual_max,
            "wis_weight": self.wis_weight,
            "no_regret_tolerance": self.no_regret_tolerance,
            "steps": self.steps,
            "duals": self.duals,
            "ema": self.ema,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        invariants = (
            "coverage_tolerances",
            "tail_tolerances",
            "dual_learning_rate",
            "ema_decay",
            "dual_max",
            "wis_weight",
            "no_regret_tolerance",
        )
        current = self.state_dict()
        if any(current[name] != state[name] for name in invariants):
            raise RuntimeError("Dual controller configuration changed on resume.")
        self.steps = {scope: int(state["steps"][scope]) for scope in SCOPES}
        self.duals = {
            scope: {
                "coverage_under": [
                    float(value) for value in state["duals"][scope]["coverage_under"]
                ],
                "coverage_over": [
                    float(value) for value in state["duals"][scope]["coverage_over"]
                ],
                "lower_tail": [
                    float(value) for value in state["duals"][scope]["lower_tail"]
                ],
                "upper_tail": [
                    float(value) for value in state["duals"][scope]["upper_tail"]
                ],
                "source_regret": float(state["duals"][scope]["source_regret"]),
            }
            for scope in SCOPES
        }
        self.ema = {
            scope: None if state["ema"][scope] is None else dict(state["ema"][scope])
            for scope in SCOPES
        }


__all__ = [
    "ActionIntervalMetrics",
    "METHOD",
    "PrimalDualIntervalController",
    "difficulty_bucket",
    "interval_metrics_per_action",
]
