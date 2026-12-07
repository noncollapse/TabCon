"""Ground-truth metrics for latent-mean oracle episodes."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from tabcon.models.epihead import (
    EpiRegressorBatch,
    TabPFNEpiRegressor,
)


def central_interval_score(
    lower: np.ndarray,
    upper: np.ndarray,
    target: np.ndarray,
    coverage: float,
) -> float:
    alpha = 1.0 - coverage
    score = upper - lower
    score += (2.0 / alpha) * (lower - target) * (target < lower)
    score += (2.0 / alpha) * (target - upper) * (target > upper)
    return float(np.mean(score))


@torch.no_grad()
def evaluate_oracle_batch(
    model: TabPFNEpiRegressor,
    batch: EpiRegressorBatch,
    coverages: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95),
) -> dict[str, Any]:
    model.fit_context(batch)
    metrics: dict[str, Any] = {
        "nll": float(model.raw_oracle_nll(batch).item()),
    }
    quantile_levels = sorted(
        {0.5}
        | {
            value
            for coverage in coverages
            for value in ((1 - coverage) / 2, 1 - (1 - coverage) / 2)
        }
    )
    quantiles = model.predict_f_quantiles(batch.X_query_raw, quantile_levels)
    median = quantiles[0.5]
    metrics["median_rmse"] = float(
        np.sqrt(np.mean((median - batch.f_query_oracle_raw) ** 2))
    )
    for coverage in coverages:
        alpha = 1.0 - coverage
        lower = quantiles[alpha / 2]
        upper = quantiles[1 - alpha / 2]
        inside = (batch.f_query_oracle_raw >= lower) & (
            batch.f_query_oracle_raw <= upper
        )
        prefix = f"coverage_{int(round(100 * coverage))}"
        metrics[prefix] = float(inside.mean())
        metrics[f"length_{int(round(100 * coverage))}"] = float(np.mean(upper - lower))
        metrics[f"interval_score_{int(round(100 * coverage))}"] = (
            central_interval_score(
                lower,
                upper,
                batch.f_query_oracle_raw,
                coverage,
            )
        )
    return metrics


