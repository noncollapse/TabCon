"""Top-2 logistic-normal actions and exact task-level interval scores."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch

from tabpfn.architectures.base.bar_distribution import BarDistribution

from tabcon.models.residual import COVERAGES, central_interval_score_tensor


@dataclass(frozen=True)
class ContinuousPolicyBatch:
    """Continuous actions sampled around one task-level Router state."""

    relative_logits: torch.Tensor
    dense_weights: torch.Tensor
    weights: torch.Tensor
    log_prob: torch.Tensor
    exploration_sigma: float


def sample_continuous_weights(
    mean_logits: torch.Tensor,
    *,
    sample_count: int,
    exploration_sigma: float,
    top_k: int = 2,
) -> ContinuousPolicyBatch:
    """Sample continuous expert weights with antithetic logistic-normal noise.

    The first declared expert is the reference logit. The remaining relative logits
    parameterize the interior of the corresponding probability simplex.
    """

    if mean_logits.ndim != 1 or mean_logits.numel() != 3:
        raise ValueError("mean_logits must contain Source, Shrink, and Expand.")
    if sample_count < 2 or sample_count % 2:
        raise ValueError("sample_count must be a positive even integer >= 2.")
    if not math.isfinite(exploration_sigma) or exploration_sigma <= 0.0:
        raise ValueError("exploration_sigma must be finite and positive.")
    if int(top_k) != 2:
        raise ValueError("TabCon uses exactly two active experts.")

    mean_relative = mean_logits[1:] - mean_logits[0]
    half = sample_count // 2
    epsilon = torch.randn(
        half,
        mean_logits.numel() - 1,
        device=mean_logits.device,
        dtype=mean_logits.dtype,
    )
    epsilon = torch.cat([epsilon, -epsilon], dim=0)
    sampled_relative = mean_relative.unsqueeze(0) + float(exploration_sigma) * epsilon
    reference = torch.zeros(
        sample_count,
        1,
        device=mean_logits.device,
        dtype=mean_logits.dtype,
    )
    action_logits = torch.cat([reference, sampled_relative], dim=-1)
    dense_weights = action_logits.softmax(dim=-1)
    dense_floor = torch.finfo(dense_weights.dtype).tiny
    dense_weights = dense_weights.clamp_min(dense_floor)
    dense_weights = dense_weights / dense_weights.sum(dim=-1, keepdim=True).clamp_min(
        1e-12
    )
    selected = torch.topk(dense_weights, k=int(top_k), dim=-1).indices
    mask = torch.zeros_like(dense_weights).scatter(-1, selected, 1.0)
    weights = dense_weights * mask
    active_floor = torch.finfo(dense_weights.dtype).tiny
    weights = torch.where(mask.bool(), weights.clamp_min(active_floor), weights)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    # Detaching the sampled action is required for the score-function gradient.
    action = sampled_relative.detach()
    centered = (action - mean_relative.unsqueeze(0)) / float(exploration_sigma)
    log_prob = (
        -0.5 * centered.square()
        - math.log(float(exploration_sigma))
        - 0.5 * math.log(2.0 * math.pi)
    ).sum(dim=-1)
    return ContinuousPolicyBatch(
        relative_logits=sampled_relative,
        dense_weights=dense_weights,
        weights=weights,
        log_prob=log_prob,
        exploration_sigma=float(exploration_sigma),
    )


def batched_mixture_logits(
    logits_by_expert: Sequence[torch.Tensor],
    weights: torch.Tensor,
) -> torch.Tensor:
    """Construct one full bar distribution for every continuous action."""

    if len(logits_by_expert) != 3:
        raise ValueError("Expected Source, Shrink, and Expand distributions.")
    shape = logits_by_expert[0].shape
    if len(shape) != 2 or any(item.shape != shape for item in logits_by_expert):
        raise ValueError("Expert logits must share shape (n_query, n_bars).")
    if weights.ndim != 2 or weights.shape[-1] != len(logits_by_expert):
        raise ValueError("weights must align with the declared experts.")
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Continuous mixture weights must be finite and nonnegative.")
    normalized = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    probabilities = torch.stack(
        [item.float().softmax(dim=-1) for item in logits_by_expert], dim=0
    )
    mixed = torch.einsum("ae,eqb->aqb", normalized.float(), probabilities)
    return mixed.clamp_min(1e-12).log()


@torch.no_grad()
def wis_per_action(
    logits: torch.Tensor,
    target: torch.Tensor,
    criterion: BarDistribution,
) -> torch.Tensor:
    """Return exact canonical WIS for every action, averaged over all queries."""

    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
    if logits.ndim != 3:
        raise ValueError("logits must have shape (actions, queries, bars).")
    if target.ndim != 1 or target.shape[0] != logits.shape[1]:
        raise ValueError("target must align with the query dimension.")
    target_2d = target.float().unsqueeze(0)
    median = criterion.icdf(logits, 0.5)
    terms = [0.5 * (target_2d - median).abs()]
    for coverage in COVERAGES:
        alpha = 1.0 - float(coverage)
        lower = criterion.icdf(logits, alpha / 2.0)
        upper = criterion.icdf(logits, 1.0 - alpha / 2.0)
        interval_score = central_interval_score_tensor(
            lower,
            upper,
            target_2d,
            coverage,
        )
        terms.append((alpha / 2.0) * interval_score)
    return torch.stack(terms, dim=-1).sum(dim=-1).mean(dim=-1) / (len(COVERAGES) + 0.5)


def leave_one_out_policy_loss(
    log_prob: torch.Tensor,
    reward: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unbiased score-function loss with an action-independent LOO baseline."""

    if log_prob.shape != reward.shape or reward.ndim != 1:
        raise ValueError("log_prob and reward must be aligned one-dimensional tensors.")
    if reward.numel() < 2:
        raise ValueError("At least two actions are required for a LOO baseline.")
    baseline = (reward.sum() - reward) / float(reward.numel() - 1)
    advantage = reward - baseline
    loss = -(advantage.detach() * log_prob).mean()
    return loss, advantage.detach()


def linear_exploration_sigma(
    step: int,
    total_steps: int,
    *,
    start: float,
    end: float,
) -> float:
    if total_steps < 1 or not 1 <= step <= total_steps:
        raise ValueError("step must lie in [1, total_steps].")
    if start <= 0.0 or end <= 0.0:
        raise ValueError("Exploration endpoints must be positive.")
    fraction = 0.0 if total_steps == 1 else (step - 1) / float(total_steps - 1)
    return float(start + fraction * (end - start))


__all__ = [
    "ContinuousPolicyBatch",
    "batched_mixture_logits",
    "leave_one_out_policy_loss",
    "linear_exploration_sigma",
    "sample_continuous_weights",
    "wis_per_action",
]
