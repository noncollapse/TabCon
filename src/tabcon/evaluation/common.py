from __future__ import annotations
from tabcon.inference import (
    TabConPredictor as TabConPredictor,
    SystemSpec as SystemSpec,
)
import csv
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Iterable
import numpy as np
import torch
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion
from tabcon.models.epihead import EpiRegressorBatch, TabPFNEpiRegressor
from tabcon.baselines.amp import amp_mean_draws_from_tabpfn
from tabcon.metrics import central_interval_score
from tabcon.models.backbone import reuse_loaded_model_specs

COVERAGES: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95)
METHODS: tuple[str, ...] = (
    "Native",
    "Global",
    "TabCon",
    "Bootstrap",
    "AMP",
)
EVALUATOR_METHODS: tuple[str, ...] = (
    "Native",
    "Global",
    "TabCon",
    "Bootstrap",
    "AMP",
)
AMP_B = 50
AMP_N = 50
AMP_GRID_SIZE = 512
AMP_RHO = 0.99


def normalize_methods(methods: Iterable[str] | None = None) -> tuple[str, ...]:
    if methods is None:
        return METHODS
    selected = tuple((str(method) for method in methods))
    if not selected:
        raise ValueError("At least one method is required.")
    duplicates = sorted({method for method in selected if selected.count(method) > 1})
    if duplicates:
        raise ValueError(f"Duplicate methods are not allowed: {duplicates}")
    unknown = set(selected) - set(METHODS)
    if unknown:
        raise ValueError(f"Unsupported evaluation methods: {sorted(unknown)}")
    return selected


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_status(output_dir: Path, block: str, status: str, **extra: Any) -> None:
    write_json(
        output_dir / "status.json",
        {"block": block, "status": status, "updated_at": now_iso(), **extra},
    )


def make_base(*, device: str, n_estimators: int, seed: int) -> TabPFNRegressor:
    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V3,
        n_estimators=n_estimators,
        auto_scale_n_estimators=False,
        device=device,
        fit_mode="fit_preprocessors",
        inference_precision="autocast" if device != "cpu" else torch.float32,
        show_progress_bar=False,
        random_state=seed,
    )


def quantile_levels(coverages: Iterable[float] = COVERAGES) -> list[float]:
    levels = {0.5}
    for coverage in coverages:
        alpha = 1.0 - coverage
        levels.add(alpha / 2)
        levels.add(1.0 - alpha / 2)
    return sorted((float(x) for x in levels))


def take_rows(values: Any, indices: np.ndarray) -> Any:
    return values.iloc[indices] if hasattr(values, "iloc") else values[indices]


def validate_interval(truth: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> None:
    if (
        truth.ndim != 1 or not len(truth)
        or lower.shape != truth.shape or upper.shape != truth.shape
    ):
        raise ValueError("Expected one interval per test row")
    valid = np.isfinite(truth) & np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)
    if not valid.all():
        raise ValueError("Nonfinite oracle value or invalid interval endpoints")


def metrics_from_quantiles(
    quantiles: dict[float, np.ndarray],
    target: np.ndarray,
    *,
    include_prefix: str = "",
    coverages: Iterable[float] = COVERAGES,
) -> dict[str, float]:
    target = np.asarray(target, dtype=np.float64)
    center = np.asarray(quantiles[0.5], dtype=np.float64)
    out: dict[str, float] = {
        f"{include_prefix}median_rmse": float(np.sqrt(np.mean((center - target) ** 2)))
    }
    for coverage in coverages:
        alpha = 1.0 - coverage
        suffix = int(round(coverage * 100))
        lower = np.asarray(quantiles[alpha / 2], dtype=np.float64)
        upper = np.asarray(quantiles[1.0 - alpha / 2], dtype=np.float64)
        covered = (target >= lower) & (target <= upper)
        out[f"{include_prefix}coverage_{suffix}"] = float(np.mean(covered))
        out[f"{include_prefix}abs_cov_error_{suffix}"] = float(
            abs(out[f"{include_prefix}coverage_{suffix}"] - coverage)
        )
        out[f"{include_prefix}length_{suffix}"] = float(np.mean(upper - lower))
        out[f"{include_prefix}interval_score_{suffix}"] = central_interval_score(
            lower, upper, target, coverage
        )
    return out


class Evaluator:
    def __init__(self, spec: SystemSpec, *, device: str, n_estimators: int, seed: int):
        self.spec = spec
        self.loaded = False
        self.device = device
        self.n_estimators = n_estimators
        self.seed = seed
        if spec.kind == "native":
            self.model: Any = make_base(
                device=device, n_estimators=n_estimators, seed=seed
            )
        elif spec.kind == "bar":
            self.model = TabPFNEpiRegressor(
                make_base(device=device, n_estimators=n_estimators, seed=seed),
                target_mode=spec.target_mode or "residual_mean",
            )
        elif spec.kind == "bootstrap":
            self.model = None
        else:
            raise ValueError(f"Unknown system kind: {spec.kind}")

    def _fit_and_load(self, batch: EpiRegressorBatch) -> None:
        if self.spec.kind == "native":
            self.model.fit(batch.X_context_raw, batch.y_context_noisy_raw)
            return
        if self.spec.kind == "bar":
            self.model.fit_context(batch)
            if not self.loaded:
                if not self.spec.checkpoint:
                    raise ValueError(f"Missing checkpoint for {self.spec.name}")
                self.model.load_sidecar(self.spec.checkpoint)
                self.loaded = True

    def quantiles(
        self, batch: EpiRegressorBatch, levels: list[float]
    ) -> dict[float, np.ndarray]:
        self._fit_and_load(batch)
        if self.spec.kind == "native":
            values = self.model.predict(
                batch.X_query_raw, output_type="quantiles", quantiles=list(levels)
            )
            return {level: np.asarray(value) for level, value in zip(levels, values)}
        values = self.model.predict_f_quantiles(batch.X_query_raw, tuple(levels))
        return {float(level): np.asarray(values[float(level)]) for level in levels}



    def nll(self, batch: EpiRegressorBatch, target: np.ndarray) -> float | None:
        if self.spec.kind == "bootstrap":
            return None
        if self.spec.kind == "native":
            full = self.model.predict(batch.X_query_raw, output_type="full")
            criterion = full["criterion"]
            logits = full["logits"]
            target_tensor = torch.as_tensor(
                target, dtype=torch.float32, device=logits.device
            )
            return float(criterion(logits, target_tensor).mean().item())
        if self.spec.kind == "bar":
            return float(self.model.raw_oracle_nll(batch).item())
        return None


def bootstrap_quantiles(
    batch: EpiRegressorBatch,
    levels: list[float],
    *,
    device: str,
    n_estimators: int,
    repeats: int,
    seed: int,
) -> dict[float, np.ndarray]:
    rng = np.random.default_rng(seed)
    base = make_base(device=device, n_estimators=n_estimators, seed=seed)
    predictions: list[np.ndarray] = []
    n = len(batch.y_context_noisy_raw)
    for repeat in range(repeats):
        indices = rng.integers(0, n, size=n)
        base.random_state = seed + repeat
        base.fit(
            take_rows(batch.X_context_raw, indices), batch.y_context_noisy_raw[indices]
        )
        if repeat == 0:
            reuse_loaded_model_specs(base)
        predictions.append(
            np.asarray(base.predict(batch.X_query_raw, output_type="mean"))
        )
    stacked = np.stack(predictions, axis=0)
    return {level: np.quantile(stacked, level, axis=0) for level in levels}


def amp_quantiles(
    batch: EpiRegressorBatch,
    levels: list[float],
    *,
    device: str,
    n_estimators: int,
    seed: int,
    b_chains: int = AMP_B,
    n_forward: int = AMP_N,
    rho: float = AMP_RHO,
    grid_size: int = AMP_GRID_SIZE,
) -> dict[float, np.ndarray]:
    base = make_base(device=device, n_estimators=n_estimators, seed=seed)
    base.fit(batch.X_context_raw, batch.y_context_noisy_raw)
    draws = amp_mean_draws_from_tabpfn(
        base,
        batch.X_query_raw,
        n_context=len(batch.X_context_raw),
        n_features=int(batch.X_query_raw.shape[1]),
        seed=seed,
        b_chains=b_chains,
        n_forward=n_forward,
        rho=rho,
        grid_size=grid_size,
    )
    return {level: np.quantile(draws, level, axis=0) for level in levels}


def evaluate_amp_batch(
    batch: EpiRegressorBatch,
    *,
    target: np.ndarray | None = None,
    device: str,
    n_estimators: int,
    amp_seed: int,
    include_nll: bool = True,
    amp_b: int = AMP_B,
    amp_n: int = AMP_N,
    amp_rho: float = AMP_RHO,
    amp_grid_size: int = AMP_GRID_SIZE,
    coverages: Iterable[float] = COVERAGES,
) -> dict[str, Any]:
    coverages = tuple((float(coverage) for coverage in coverages))
    levels = quantile_levels(coverages)
    target_array = np.asarray(
        batch.f_query_oracle_raw if target is None else target, dtype=np.float32
    )
    if target is not None:
        batch = EpiRegressorBatch(
            X_context_raw=batch.X_context_raw,
            y_context_noisy_raw=batch.y_context_noisy_raw,
            X_query_raw=batch.X_query_raw,
            f_query_oracle_raw=target_array,
        )
    quantiles = amp_quantiles(
        batch,
        levels,
        device=device,
        n_estimators=n_estimators,
        seed=amp_seed,
        b_chains=amp_b,
        n_forward=amp_n,
        rho=amp_rho,
        grid_size=amp_grid_size,
    )
    metrics: dict[str, Any] = metrics_from_quantiles(
        quantiles, target_array, coverages=coverages
    )
    if include_nll:
        metrics["nll"] = None
    metrics.update(
        {
            "amp_B": int(amp_b),
            "amp_N": int(amp_n),
            "amp_rho": float(amp_rho),
            "amp_grid_size": int(amp_grid_size),
            "amp_target": "conditional_mean",
            "_center": quantiles[0.5],
            "_quantiles": quantiles,
        }
    )
    return metrics


def build_evaluators(selected, *, device, n_estimators, seed, methods=None):
    evaluators = {}
    for name in normalize_methods(methods):
        if name in {"Bootstrap", "AMP"}:
            continue
        if name == "Native":
            spec = SystemSpec(name, "native")
        elif name == "Global":
            final = selected.get("systems", {}).get("TabCon", {})
            if not final.get("source_checkpoint"):
                raise ValueError("TabCon is missing its Global checkpoint path.")
            spec = SystemSpec(
                name, "bar", checkpoint=final["source_checkpoint"],
                target_mode="residual_mean",
            )
        else:
            entry = selected.get("systems", {}).get(name)
            if not entry or not entry.get("checkpoint"):
                raise ValueError(f"Missing checkpoint configuration for {name!r}.")
            spec = SystemSpec(
                name=name,
                **{
                    k: entry.get(k)
                    for k in [
                        "kind",
                        "checkpoint",
                        "target_mode",
                        "source_checkpoint",
                        "expert_checkpoint",
                    ]
                },
            )
        if spec.kind == "tabcon":
            evaluators[name] = TabConPredictor(
                spec, device=device, n_estimators=n_estimators, seed=seed
            )
        elif spec.kind in {"native", "bar"}:
            evaluators[name] = Evaluator(
                spec, device=device, n_estimators=n_estimators, seed=seed
            )
        else:
            raise ValueError(f"Unsupported paper model: {spec.kind!r}.")
    return evaluators


def evaluate_batch_methods(
    batch: EpiRegressorBatch,
    evaluators: dict[str, Evaluator],
    *,
    methods: Iterable[str] | None = None,
    target: np.ndarray | None = None,
    device: str,
    bootstrap_repeats: int,
    bootstrap_seed: int,
    bootstrap_n_estimators: int | None = None,
    amp_seed: int | None = None,
    amp_b: int = AMP_B,
    amp_n: int = AMP_N,
    amp_rho: float = AMP_RHO,
    amp_grid_size: int = AMP_GRID_SIZE,
    amp_n_estimators: int | None = None,
    include_nll: bool = True,
    coverages: Iterable[float] = COVERAGES,
) -> dict[str, dict[str, Any]]:
    selected_methods = normalize_methods(methods)
    coverages = tuple((float(coverage) for coverage in coverages))
    levels = quantile_levels(coverages)
    target_array = np.asarray(
        batch.f_query_oracle_raw if target is None else target, dtype=np.float32
    )
    if target is not None:
        batch = EpiRegressorBatch(
            X_context_raw=batch.X_context_raw,
            y_context_noisy_raw=batch.y_context_noisy_raw,
            X_query_raw=batch.X_query_raw,
            f_query_oracle_raw=target_array,
        )
    out: dict[str, dict[str, Any]] = {}
    for name in selected_methods:
        if name in {"Bootstrap", "AMP"}:
            continue
        if name not in evaluators:
            raise KeyError(f"No evaluator was built for requested method {name!r}.")
        quantiles = evaluators[name].quantiles(batch, levels)
        metrics = metrics_from_quantiles(quantiles, target_array, coverages=coverages)
        if include_nll:
            metrics["nll"] = evaluators[name].nll(batch, target_array)
        metrics["_center"] = quantiles[0.5]
        metrics["_quantiles"] = quantiles
        out[name] = metrics
    if "Bootstrap" in selected_methods:
        if bootstrap_n_estimators is None:
            if evaluators:
                bootstrap_n_estimators = next(iter(evaluators.values())).n_estimators
            elif amp_n_estimators is not None:
                bootstrap_n_estimators = amp_n_estimators
            else:
                raise ValueError(
                    "Bootstrap evaluation requires bootstrap_n_estimators when no model evaluator is active."
                )
        bq = bootstrap_quantiles(
            batch,
            levels,
            device=device,
            n_estimators=int(bootstrap_n_estimators),
            repeats=bootstrap_repeats,
            seed=bootstrap_seed,
        )
        metrics = metrics_from_quantiles(bq, target_array, coverages=coverages)
        if include_nll:
            metrics["nll"] = None
        metrics["_center"] = bq[0.5]
        metrics["_quantiles"] = bq
        out["Bootstrap"] = metrics
    if "AMP" in selected_methods:
        if evaluators:
            amp_n_estimators = next(iter(evaluators.values())).n_estimators
        elif amp_n_estimators is None:
            raise ValueError(
                "AMP evaluation requires at least one evaluator to infer n_estimators."
            )
        out["AMP"] = evaluate_amp_batch(
            batch,
            target=target_array,
            device=device,
            n_estimators=int(amp_n_estimators),
            amp_seed=bootstrap_seed + 13579 if amp_seed is None else amp_seed,
            include_nll=include_nll,
            amp_b=amp_b,
            amp_n=amp_n,
            amp_rho=amp_rho,
            amp_grid_size=amp_grid_size,
            coverages=coverages,
        )
    return out


def rows_without_arrays(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned = []
    for row in rows:
        cleaned.append(
            {
                key: value
                for key, value in row.items()
                if not isinstance(value, (np.ndarray, dict))
                and (not key.startswith("_"))
            }
        )
    return cleaned


def write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = rows_without_arrays(rows)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mean_or_none(values: list[Any]) -> float | None:
    numeric = [float(value) for value in values if value is not None and value != ""]
    if not numeric:
        return None
    finite = [value for value in numeric if math.isfinite(value)]
    return float(np.mean(finite)) if finite else None


def summarize_rows(
    rows: list[dict[str, Any]], *, group_fields: tuple[str, ...]
) -> dict[str, dict[str, dict[str, float | None]]]:
    clean = rows_without_arrays(rows)
    metric_keys = sorted(
        {
            key
            for row in clean
            for key, value in row.items()
            if key not in set(group_fields) | {"system", "head", "method"}
            and isinstance(value, (int, float, np.integer, np.floating))
        }
    )
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in clean:
        group = "::".join((str(row[field]) for field in group_fields))
        system = str(row["system"])
        grouped.setdefault(group, {}).setdefault(system, []).append(row)
    summary: dict[str, dict[str, dict[str, float | None]]] = {}
    for group, by_system in grouped.items():
        summary[group] = {}
        for system, selected in by_system.items():
            summary[group][system] = {
                metric: mean_or_none([row.get(metric) for row in selected])
                for metric in metric_keys
            }
    return summary


def validate_paired_keys(
    rows: list[dict[str, Any]],
    *,
    key_fields: tuple[str, ...],
    methods: tuple[str, ...] = METHODS,
) -> dict[str, Any]:
    expected = set(methods)
    groups: dict[tuple[Any, ...], set[str]] = {}
    for row in rows_without_arrays(rows):
        key = tuple((row[field] for field in key_fields))
        groups.setdefault(key, set()).add(str(row["system"]))
    bad = [
        {"key": list(key), "systems": sorted(systems)}
        for key, systems in groups.items()
        if systems != expected
    ]
    return {
        "ok": not bad,
        "key_fields": list(key_fields),
        "groups": len(groups),
        "bad_count": len(bad),
        "bad_examples": bad[:20],
    }


def write_block_outputs(
    output_dir: Path,
    *,
    block: str,
    rows: list[dict[str, Any]],
    key_fields: tuple[str, ...],
    group_fields: tuple[str, ...],
    run_config: dict[str, Any],
    methods: Iterable[str] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "run_config.json", run_config)
    write_csv_rows(output_dir / "raw_metrics.csv", rows)
    summary = summarize_rows(rows, group_fields=group_fields)
    write_json(output_dir / "summary.json", summary)
    paired = validate_paired_keys(
        rows, key_fields=key_fields, methods=normalize_methods(methods)
    )
    write_json(output_dir / "paired_validation.json", paired)
    if not paired["ok"]:
        raise RuntimeError(
            f"Paired-key validation failed for {block}: {paired['bad_examples'][:3]}"
        )
    write_status(output_dir, block, "finished", rows=len(rows), groups=paired["groups"])


def ensure_no_bad_values(rows: list[dict[str, Any]]) -> None:
    for row in rows_without_arrays(rows):
        for key, value in row.items():
            if isinstance(value, (float, np.floating)) and (
                not math.isfinite(float(value))
            ):
                if key == "nll":
                    continue
                raise ValueError(f"Non-finite metric {key}={value} in row {row}")


def set_telemetry_off() -> None:
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
