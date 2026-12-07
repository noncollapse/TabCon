"""Approximate martingale posterior baseline for TabPFN predictive summaries.

This implements the AMP construction from
"Uncertainty Quantification for Prior-Data Fitted Networks using Martingale
Posteriors" as an evaluation-only baseline.  The target summary here is the
conditional mean, so each chain returns one draw of
E[Y | x, D] approximated by the empirical mean of the generated forward labels.
"""

from __future__ import annotations
import math
from typing import Any
import numpy as np
import torch


def _normal_icdf(values: torch.Tensor) -> torch.Tensor:
    if hasattr(torch.special, "ndtri"):
        return torch.special.ndtri(values)
    normal = torch.distributions.Normal(
        torch.tensor(0.0, device=values.device, dtype=values.dtype),
        torch.tensor(1.0, device=values.device, dtype=values.dtype),
    )
    return normal.icdf(values)


def _normal_cdf(values: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(values / math.sqrt(2.0)))


def _make_generator(device: torch.device, seed: int) -> torch.Generator:
    try:
        generator = torch.Generator(device=device)
    except TypeError:
        generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def _learning_rates(
    *,
    n_context: int,
    n_features: int,
    n_forward: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Finite-N AMP learning-rate schedule from Nagler and Rügamer."""
    d = max(int(n_features), 1)
    n = max(int(n_context), 1)
    beta = 0.5 + 2.0 / (1.1 * d + 4.0)
    correction = 1.0 - (1.0 + float(n_forward) / float(n)) ** (1.0 - 2.0 * beta)
    correction = math.sqrt(max(correction, 1e-12))
    i_values = torch.arange(n, n + int(n_forward), device=device, dtype=dtype)
    alphas = 2.0**beta * torch.pow(i_values + 1.0, -beta) / correction
    return torch.clamp(alphas, max=1.0)


def _icdf_grid(
    criterion: Any, logits: torch.Tensor, probabilities: torch.Tensor
) -> torch.Tensor:
    """Evaluate criterion.icdf for a scalar-probability grid.

    TabPFN's raw-space BarDistribution currently accepts scalar probability
    levels, so we loop over the grid and stack the resulting query-wise
    quantiles.
    """
    columns = [
        criterion.icdf(logits, float(probability)).to(
            device=logits.device, dtype=torch.float32
        )
        for probability in probabilities.detach().cpu().tolist()
    ]
    grid = torch.stack(columns, dim=-1)
    return torch.cummax(grid, dim=-1).values


@torch.no_grad()
def amp_mean_draws_from_tabpfn(
    base_regressor: Any,
    x_query: Any,
    *,
    n_context: int,
    n_features: int,
    seed: int,
    b_chains: int = 50,
    n_forward: int = 50,
    rho: float = 0.99,
    grid_size: int = 512,
    eps: float = 1e-06,
) -> np.ndarray:
    """Return AMP posterior draws for the TabPFN predictive mean.

    Returns an array with shape ``(b_chains, n_query)``.
    """
    full = base_regressor.predict(x_query, output_type="full")
    criterion = full["criterion"]
    logits = full["logits"]
    device = logits.device
    dtype = torch.float32
    q_grid = torch.linspace(eps, 1.0 - eps, int(grid_size), device=device, dtype=dtype)
    y_grid = _icdf_grid(criterion, logits, q_grid).to(dtype=dtype)
    n_query, n_grid = y_grid.shape
    if n_grid < 2:
        raise ValueError("AMP grid_size must be at least 2.")
    b_chains = int(b_chains)
    n_forward = int(n_forward)
    rho = float(rho)
    denom = math.sqrt(max(1.0 - rho * rho, 1e-12))
    generator = _make_generator(device, seed)
    f_values = q_grid.view(1, 1, n_grid).expand(b_chains, n_query, n_grid).clone()
    y_values = y_grid.unsqueeze(0).expand(b_chains, n_query, n_grid)
    sample_sum = torch.zeros((b_chains, n_query), device=device, dtype=dtype)
    alphas = _learning_rates(
        n_context=n_context,
        n_features=n_features,
        n_forward=n_forward,
        device=device,
        dtype=dtype,
    )
    for step in range(n_forward):
        u = torch.rand(
            (b_chains, n_query), device=device, dtype=dtype, generator=generator
        ).clamp(eps, 1.0 - eps)
        indices_hi = torch.searchsorted(
            f_values.contiguous(), u.unsqueeze(-1).contiguous(), right=False
        ).squeeze(-1)
        indices_hi = indices_hi.clamp(0, n_grid - 1)
        indices_lo = (indices_hi - 1).clamp(0, n_grid - 1)
        f_lo = f_values.gather(-1, indices_lo.unsqueeze(-1)).squeeze(-1)
        f_hi = f_values.gather(-1, indices_hi.unsqueeze(-1)).squeeze(-1)
        y_lo = y_values.gather(-1, indices_lo.unsqueeze(-1)).squeeze(-1)
        y_hi = y_values.gather(-1, indices_hi.unsqueeze(-1)).squeeze(-1)
        fraction = ((u - f_lo) / (f_hi - f_lo).clamp_min(eps)).clamp(0.0, 1.0)
        y_sample = y_lo + fraction * (y_hi - y_lo)
        sample_sum += y_sample
        z_f = _normal_icdf(f_values.clamp(eps, 1.0 - eps))
        z_v = _normal_icdf(u.clamp(eps, 1.0 - eps)).unsqueeze(-1)
        h_value = _normal_cdf((z_f - rho * z_v) / denom)
        alpha = alphas[step]
        f_values = ((1.0 - alpha) * f_values + alpha * h_value).clamp(eps, 1.0 - eps)
        f_values = torch.cummax(f_values, dim=-1).values
    draws = sample_sum / float(n_forward)
    return draws.detach().cpu().numpy()


