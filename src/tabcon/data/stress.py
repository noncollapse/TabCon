"""Stress regimes and Native predictive diagnostics used by training/evaluation."""

from typing import Any
import numpy as np
import torch
from tabpfn import TabPFNRegressor
from tabcon.metrics import central_interval_score

STRESSES = (
    "regular_control",
    "near_constant",
    "bounded",
    "quantized",
    "discontinuous",
    "near_zero",
    "high_noise",
    "heavy_tail_noise",
    "asymmetric_extreme_outlier",
    "heteroscedastic",
    "categorical_missing",
)


def native_metrics(base: TabPFNRegressor, batch: Any) -> dict[str, Any]:
    full = base.predict(batch.X_query_raw, output_type="full")
    criterion = full["criterion"]
    logits = full["logits"]
    target = torch.as_tensor(
        batch.f_query_oracle_raw, dtype=torch.float32, device=logits.device
    )
    target_np = batch.f_query_oracle_raw
    median = criterion.icdf(logits, 0.5).cpu().numpy()
    row: dict[str, Any] = {
        "system": "native_tabpfn_predictive",
        "median_rmse": float(np.sqrt(np.mean((median - target_np) ** 2))),
    }
    for coverage in (0.5, 0.8, 0.9, 0.95):
        alpha = 1.0 - coverage
        lower = criterion.icdf(logits, alpha / 2).cpu().numpy()
        upper = criterion.icdf(logits, 1 - alpha / 2).cpu().numpy()
        suffix = int(round(100 * coverage))
        row[f"coverage_{suffix}"] = float(
            np.mean((target_np >= lower) & (target_np <= upper))
        )
        row[f"length_{suffix}"] = float(np.mean(upper - lower))
        row[f"interval_score_{suffix}"] = central_interval_score(
            lower, upper, target_np, coverage
        )
    row["nll"] = float(criterion(logits, target).mean().item())
    return row
