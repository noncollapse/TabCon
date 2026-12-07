"""Core tensors, losses, metrics, and models for difficulty-conditioned MoE.

The synthetic generator's family labels are never used as routing targets.
Training-only difficulty supervision is computed from the oracle error of the
frozen Native TabPFN mean. At inference time the router receives only frozen
TabPFN query embeddings.
"""

from __future__ import annotations
import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence
import torch
from torch import nn
from tabpfn.architectures.base.bar_distribution import BarDistribution
from tabcon.models.epihead import (
    EpiHead,
    EpiRegressorBatch,
    TabPFNEpiRegressor,
    iter_aligned_embeddings,
)
from tabcon.models.checkpoints import build_head_from_state, load_head_state
from tabcon.models.distributions import midpoint_crps as midpoint_crps
from tabcon.models.distributions import native_probs_in_residual_coordinate

COVERAGES: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95)
DIFFICULTY_LEVELS: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95)
DIFFICULTY_WEIGHTS = torch.tensor((0.1, 0.2, 0.25, 0.35, 0.1))


@dataclass(frozen=True)
class FrozenEpisode:
    """One task represented in the common residual coordinate."""

    embeddings: tuple[torch.Tensor, ...]
    native_log_probs: tuple[torch.Tensor, ...]
    native_mean_raw: torch.Tensor
    target_residual: torch.Tensor
    raw_scale: float
    n_context: int
    n_features: int

    @property
    def estimators(self) -> int:
        return len(self.embeddings)


@dataclass(frozen=True)
class DifficultyValue:
    score: torch.Tensor
    radius_50: torch.Tensor
    radius_80: torch.Tensor
    radius_90: torch.Tensor
    radius_95: torch.Tensor
    rmse: torch.Tensor

    def as_dict(self) -> dict[str, float]:
        return {
            "difficulty_score": float(self.score.detach().item()),
            "oracle_radius_50_z": float(self.radius_50.detach().item()),
            "oracle_radius_80_z": float(self.radius_80.detach().item()),
            "oracle_radius_90_z": float(self.radius_90.detach().item()),
            "oracle_radius_95_z": float(self.radius_95.detach().item()),
            "native_center_rmse_z": float(self.rmse.detach().item()),
        }


def clone_head(head: EpiHead) -> EpiHead:
    clone = copy.deepcopy(head)
    clone.requires_grad_(True)
    return clone


def load_head(checkpoint: Path, device: torch.device | str) -> EpiHead:
    state = load_head_state(checkpoint, device=device)
    return build_head_from_state(state).to(device)


@torch.no_grad()
def materialize_episode(
    model: TabPFNEpiRegressor, batch: EpiRegressorBatch, *, estimator_seed: int
) -> FrozenEpisode:
    """Run the frozen backbone exactly once for one synthetic task."""
    model.base_regressor.random_state = int(estimator_seed)
    model.fit_context(batch)
    outputs = list(iter_aligned_embeddings(model.base_regressor, batch.X_query_raw))
    if not outputs:
        raise RuntimeError("TabPFN returned no aligned estimator outputs.")
    native_log_probs, native_mean_raw = native_probs_in_residual_coordinate(
        model, outputs
    )
    embeddings = tuple((output.embedding.detach().float() for output in outputs))
    oracle = torch.as_tensor(
        batch.f_query_oracle_raw, dtype=torch.float32, device=native_mean_raw.device
    )
    target = (oracle - native_mean_raw) / model.residual_raw_scale()
    tensors = (*embeddings, *native_log_probs, native_mean_raw, target)
    if not all((torch.isfinite(tensor).all() for tensor in tensors)):
        raise FloatingPointError("Frozen task materialization produced NaN/Inf.")
    return FrozenEpisode(
        embeddings=embeddings,
        native_log_probs=native_log_probs,
        native_mean_raw=native_mean_raw.detach().float(),
        target_residual=target.detach().float(),
        raw_scale=float(model.residual_raw_scale()),
        n_context=int(batch.X_context_raw.shape[0]),
        n_features=int(batch.X_context_raw.shape[1]),
    )


def difficulty_from_target(target_residual: torch.Tensor) -> DifficultyValue:
    """Measure required residual radius without using mapping-family labels.

    The score lives in log residual-z units. It combines central and tail
    radii, plus RMSE, so a task is not called hard solely because of one outlier.
    """
    if target_residual.ndim != 1 or target_residual.numel() < 8:
        raise ValueError("Difficulty requires at least eight oracle query targets.")
    absolute = target_residual.detach().abs().float()
    levels = torch.tensor(
        DIFFICULTY_LEVELS, device=absolute.device, dtype=absolute.dtype
    )
    radii = torch.quantile(absolute, levels)
    rmse = target_residual.detach().float().square().mean().sqrt()
    components = torch.cat([radii, rmse[None]])
    weights = DIFFICULTY_WEIGHTS.to(components.device, components.dtype)
    required_radius = (components * weights).sum().clamp_min(1e-06)
    return DifficultyValue(
        score=required_radius.log(),
        radius_50=radii[0],
        radius_80=radii[1],
        radius_90=radii[2],
        radius_95=radii[3],
        rmse=rmse,
    )


def head_estimator_logits(head: EpiHead, frozen: FrozenEpisode) -> list[torch.Tensor]:
    parameter = next(head.parameters())
    return [
        head(embedding.to(device=parameter.device, dtype=parameter.dtype)).float()
        for embedding in frozen.embeddings
    ]


def ensemble_logits(estimator_logits: Sequence[torch.Tensor]) -> torch.Tensor:
    if not estimator_logits:
        raise ValueError("At least one estimator distribution is required.")
    probabilities = torch.stack(
        [logits.float().softmax(dim=-1) for logits in estimator_logits], dim=0
    ).mean(dim=0)
    return probabilities.clamp_min(1e-12).log()


def central_interval_score_tensor(
    lower: torch.Tensor, upper: torch.Tensor, target: torch.Tensor, coverage: float
) -> torch.Tensor:
    alpha = 1.0 - float(coverage)
    return (
        upper
        - lower
        + 2.0 / alpha * (lower - target) * (target < lower)
        + 2.0 / alpha * (target - upper) * (target > upper)
    )


@torch.no_grad()
def distribution_metrics_z(
    logits: torch.Tensor, target: torch.Tensor, criterion: BarDistribution
) -> dict[str, float]:
    result: dict[str, float] = {
        "nll_z": float(criterion(logits, target).mean().item()),
        "crps_z": float(midpoint_crps(logits, target, criterion).item()),
    }
    median = criterion.icdf(logits, 0.5)
    wis_terms = [0.5 * (target - median).abs()]
    for coverage in COVERAGES:
        alpha = 1.0 - coverage
        lower = criterion.icdf(logits, alpha / 2.0)
        upper = criterion.icdf(logits, 1.0 - alpha / 2.0)
        score = central_interval_score_tensor(lower, upper, target, coverage)
        name = int(round(coverage * 100))
        result[f"coverage_{name}"] = float(
            ((target >= lower) & (target <= upper)).float().mean().item()
        )
        result[f"length_{name}_z"] = float((upper - lower).mean().item())
        result[f"interval_score_{name}_z"] = float(score.mean().item())
        wis_terms.append((1.0 - coverage) / 2.0 * score)
    result["wis_z"] = float(
        (torch.stack(wis_terms, dim=-1).sum(dim=-1) / (len(COVERAGES) + 0.5))
        .mean()
        .item()
    )
    return result


def parameter_count(module: nn.Module) -> int:
    return sum((parameter.numel() for parameter in module.parameters()))


def state_dict_cpu(module: nn.Module) -> Mapping[str, torch.Tensor]:
    return {key: value.detach().cpu() for key, value in module.state_dict().items()}
