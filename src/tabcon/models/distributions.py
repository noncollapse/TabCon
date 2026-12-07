"""Native distribution alignment on the common residual support."""

from __future__ import annotations
from typing import Sequence
import torch
from tabpfn.architectures.base.bar_distribution import BarDistribution
from tabcon.models.epihead import EpiEstimatorOutput, TabPFNEpiRegressor


def _ensemble_native_probs(
    model: TabPFNEpiRegressor, outputs: Sequence[EpiEstimatorOutput]
) -> tuple[list[torch.Tensor], torch.Tensor]:
    per_estimator = [
        model._native_probs_for_output(output).detach().float() for output in outputs
    ]
    if not per_estimator:
        raise RuntimeError("Frozen TabPFN returned no estimator outputs.")
    if model.base_regressor.average_before_softmax:
        ensemble = (
            torch.stack(
                [probability.clamp_min(1e-12).log() for probability in per_estimator],
                dim=0,
            )
            .mean(dim=0)
            .softmax(dim=-1)
        )
    else:
        ensemble = torch.stack(per_estimator, dim=0).mean(dim=0)
    return (per_estimator, ensemble.clamp_min(1e-12))


def native_probs_in_residual_coordinate(
    model: TabPFNEpiRegressor,
    outputs: Sequence[EpiEstimatorOutput],
    *,
    epsilon: float = 1e-10,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """Center Native predictive-Y distributions at the ensemble Native mean.

    The result uses the residual EpiHead's fixed z-space borders. With the
    default probability-space ensemble averaging, zero correction reconstructs
    the centered Native ensemble distribution exactly up to interpolation and
    floating-point error.
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")
    per_estimator, ensemble_probs = _ensemble_native_probs(model, outputs)
    ensemble_logits = ensemble_probs.log()
    native_mean_raw = model.base_regressor.raw_space_bardist_.mean(ensemble_logits)
    y_mean = float(model.base_regressor.y_train_mean_)
    raw_scale = model.residual_raw_scale()
    native_mean_z = (native_mean_raw - y_mean) / raw_scale
    criterion = model.base_regressor.znorm_space_bardist_
    residual_borders = criterion.borders.to(native_mean_z.device).float()
    shifted_borders = residual_borders.view(1, -1) + native_mean_z[:, None]
    residual_log_probs: list[torch.Tensor] = []
    for native_probs in per_estimator:
        cdf = criterion.cdf(native_probs.clamp_min(epsilon).log(), shifted_borders)
        cdf[..., 0] = 0.0
        cdf[..., -1] = 1.0
        probabilities = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
        probabilities = probabilities + epsilon
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
        residual_log_probs.append(probabilities.log())
    return (tuple(residual_log_probs), native_mean_raw.detach().float())


def midpoint_crps(
    logits: torch.Tensor, target: torch.Tensor, criterion: BarDistribution
) -> torch.Tensor:
    """Differentiable midpoint quadrature of the continuous CRPS integral."""
    if logits.shape[:-1] != target.shape:
        raise ValueError("Target shape must match all non-bar logit dimensions.")
    probabilities = logits.softmax(dim=-1)
    cdf_midpoint = probabilities.cumsum(dim=-1) - 0.5 * probabilities
    borders = criterion.borders.to(logits.device, logits.dtype)
    centers = 0.5 * (borders[:-1] + borders[1:])
    widths = borders[1:] - borders[:-1]
    target_cdf = (centers.view(*[1] * target.ndim, -1) >= target[..., None]).to(
        logits.dtype
    )
    return ((cdf_midpoint - target_cdf).square() * widths).sum(dim=-1).mean()
