from __future__ import annotations
import argparse
import csv
import math
import traceback
from pathlib import Path
from typing import Any
import numpy as np
import openml
import pandas as pd
from tabcon.models.epihead import EpiRegressorBatch
from tabcon.data.cc18_x import CC18Entry, CC18XPool
from tabcon.data.scm_generator import (
    NOISE_REGIMES,
    NOISE_WEIGHTS,
    TARGET_REGIMES,
    TARGET_WEIGHTS,
    _apply_target_regime,
    _mapped_node,
    _require_finite,
    _rng,
    _sample_noise,
    _soft_clip,
)
from tabcon.evaluation.common import (
    AMP_B,
    AMP_GRID_SIZE,
    AMP_N,
    AMP_RHO,
    COVERAGES,
    METHODS,
    TabConPredictor,
    build_evaluators,
    make_base,
    metrics_from_quantiles,
    quantile_levels,
    read_json,
    rows_without_arrays,
    set_telemetry_off,
    take_rows,
    validate_paired_keys,
    write_csv_rows,
    write_json,
    write_status,
)
from tabcon.baselines.amp import amp_mean_draws_from_tabpfn
from tabcon.models.backbone import reuse_loaded_model_specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected-systems", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--real-x-cache", type=Path, default=Path("data/cc18_x"))
    parser.add_argument("--seed", type=int, default=990001)
    parser.add_argument("--base-seed-offset", type=int, default=410000)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--oracle-repeats", type=int, default=3)
    parser.add_argument("--task-limit", type=int, default=None)
    parser.add_argument("--fold-limit", type=int, default=None)
    parser.add_argument("--oracle-repeat-limit", type=int, default=None)
    parser.add_argument("--bootstrap-repeats", type=int, default=30)
    parser.add_argument("--n-estimators", type=int, default=8)
    parser.add_argument("--query-chunk-size", type=int, default=2048)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--include-nll", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--amp-b", type=int, default=AMP_B)
    parser.add_argument("--amp-n", type=int, default=AMP_N)
    parser.add_argument("--amp-rho", type=float, default=AMP_RHO)
    parser.add_argument("--amp-grid-size", type=int, default=AMP_GRID_SIZE)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--coverages", type=float, nargs="+", default=list(COVERAGES))
    return parser.parse_args()


def coerce_csv_value(value: str | None) -> Any:
    if value is None or value == "":
        return None
    if value in {"True", "False"}:
        return value == "True"
    try:
        as_float = float(value)
    except ValueError:
        return value
    if (
        math.isfinite(as_float)
        and as_float.is_integer()
        and ("." not in value)
        and ("e" not in value.lower())
    ):
        return int(as_float)
    return as_float


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            {key: coerce_csv_value(value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def atomic_write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    write_csv_rows(tmp, rows)
    tmp.replace(path)


def atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    write_json(tmp, payload)
    tmp.replace(path)


def deterministic_numeric_view(frame: pd.DataFrame) -> np.ndarray:
    columns: list[np.ndarray] = []
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            fill = float(np.median(finite)) if finite.size else 0.0
            values = np.where(np.isfinite(values), values, fill)
            if finite.size:
                iqr = float(np.subtract(*np.percentile(finite, [75.0, 25.0])))
                std = float(np.std(finite))
                scale = max(iqr, std, 1e-06)
            else:
                scale = 1.0
            columns.append(_soft_clip((values - fill) / scale, 6.0))
        else:
            strings = series.astype("string").fillna("__MISSING__").astype(str)
            categories = sorted(strings.unique())
            for category in categories:
                columns.append((strings == category).to_numpy(dtype=float))
    if not columns:
        raise ValueError("official_clean_no_numeric_or_encoded_columns")
    numeric = np.column_stack(columns).astype(np.float64)
    _require_finite(numeric, "official_clean_nonfinite_numeric_view")
    return numeric


def slice_rows(values: Any, start: int, end: int) -> Any:
    if hasattr(values, "iloc"):
        return values.iloc[start:end]
    return values[start:end]


def concat_quantile_chunks(
    chunks: list[dict[float, np.ndarray]],
) -> dict[float, np.ndarray]:
    levels = sorted(chunks[0])
    return {
        level: np.concatenate([chunk[level] for chunk in chunks], axis=0)
        for level in levels
    }


def chunk_bounds(n_rows: int, chunk_size: int) -> list[tuple[int, int]]:
    if n_rows <= 0:
        raise ValueError("query set is empty")
    size = max(1, int(chunk_size))
    return [(start, min(start + size, n_rows)) for start in range(0, n_rows, size)]


def quantiles_for_evaluator(
    evaluator: Any,
    batch: EpiRegressorBatch,
    levels: list[float],
    *,
    query_chunk_size: int,
) -> dict[float, np.ndarray]:
    evaluator._fit_and_load(batch)
    chunks: list[dict[float, np.ndarray]] = []
    for start, end in chunk_bounds(len(batch.f_query_oracle_raw), query_chunk_size):
        X_chunk = slice_rows(batch.X_query_raw, start, end)
        if evaluator.spec.kind == "native":
            values = evaluator.model.predict(
                X_chunk, output_type="quantiles", quantiles=list(levels)
            )
            chunks.append(
                {level: np.asarray(value) for level, value in zip(levels, values)}
            )
        else:
            values = evaluator.model.predict_f_quantiles(X_chunk, tuple(levels))
            chunks.append(
                {float(level): np.asarray(values[float(level)]) for level in levels}
            )
    return concat_quantile_chunks(chunks)


def bootstrap_quantiles_chunked(
    batch: EpiRegressorBatch,
    levels: list[float],
    *,
    device: str,
    n_estimators: int,
    repeats: int,
    seed: int,
    query_chunk_size: int,
) -> dict[float, np.ndarray]:
    rng = np.random.default_rng(seed)
    base = make_base(device=device, n_estimators=n_estimators, seed=seed)
    predictions: list[np.ndarray] = []
    n_context = len(batch.y_context_noisy_raw)
    for repeat in range(int(repeats)):
        indices = rng.integers(0, n_context, size=n_context)
        base.random_state = seed + repeat
        base.fit(
            take_rows(batch.X_context_raw, indices), batch.y_context_noisy_raw[indices]
        )
        if repeat == 0:
            reuse_loaded_model_specs(base)
        pieces = [
            np.asarray(
                base.predict(
                    slice_rows(batch.X_query_raw, start, end), output_type="mean"
                )
            )
            for start, end in chunk_bounds(
                len(batch.f_query_oracle_raw), query_chunk_size
            )
        ]
        predictions.append(np.concatenate(pieces, axis=0))
    stacked = np.stack(predictions, axis=0)
    return {level: np.quantile(stacked, level, axis=0) for level in levels}


def amp_quantiles_chunked(
    batch: EpiRegressorBatch,
    levels: list[float],
    *,
    device: str,
    n_estimators: int,
    seed: int,
    query_chunk_size: int,
    b_chains: int,
    n_forward: int,
    rho: float,
    grid_size: int,
) -> dict[float, np.ndarray]:
    base = make_base(device=device, n_estimators=n_estimators, seed=seed)
    base.fit(batch.X_context_raw, batch.y_context_noisy_raw)
    pieces: list[np.ndarray] = []
    n_features = int(batch.X_query_raw.shape[1])
    for chunk_index, (start, end) in enumerate(
        chunk_bounds(len(batch.f_query_oracle_raw), query_chunk_size)
    ):
        draws = amp_mean_draws_from_tabpfn(
            base,
            slice_rows(batch.X_query_raw, start, end),
            n_context=len(batch.X_context_raw),
            n_features=n_features,
            seed=seed + 1009 * chunk_index,
            b_chains=b_chains,
            n_forward=n_forward,
            rho=rho,
            grid_size=grid_size,
        )
        pieces.append(draws)
    stacked = np.concatenate(pieces, axis=1)
    return {level: np.quantile(stacked, level, axis=0) for level in levels}


def maybe_nll_for_system(
    evaluator: Any, batch: EpiRegressorBatch, target: np.ndarray
) -> float | None:
    if evaluator.spec.kind == "native":
        full = evaluator.model.predict(batch.X_query_raw, output_type="full")
        criterion = full["criterion"]
        logits = full["logits"]
        import torch

        target_tensor = torch.as_tensor(
            target, dtype=torch.float32, device=logits.device
        )
        return float(criterion(logits, target_tensor).mean().item())
    if evaluator.spec.kind == "bar" and hasattr(evaluator.model, "oracle_nll"):
        return float(evaluator.model.oracle_nll(batch).item())
    return None


def evaluate_official_batch(
    batch: EpiRegressorBatch,
    evaluators: dict[str, Any],
    *,
    args: argparse.Namespace,
    bootstrap_seed: int,
    amp_seed: int,
) -> dict[str, dict[str, Any]]:
    levels = quantile_levels(args.coverages)
    target = np.asarray(batch.f_query_oracle_raw, dtype=np.float32)
    out: dict[str, dict[str, Any]] = {}
    selected_methods = set(args.methods)
    for name in evaluators:
        if name not in selected_methods:
            continue
        evaluator = evaluators[name]
        if isinstance(evaluator, TabConPredictor):
            quantiles = evaluator.evaluate_chunked(
                batch, levels, query_chunk_size=args.query_chunk_size
            )
            metrics = metrics_from_quantiles(
                quantiles, target, coverages=args.coverages
            )
            metrics["nll"] = evaluator.nll(batch, target) if args.include_nll else None
            if evaluator.last_router_weights is not None:
                (
                    metrics["router_weight_source"],
                    metrics["router_weight_shrink"],
                    metrics["router_weight_expand"],
                ) = evaluator.last_router_weights
            metrics["_quantiles"] = quantiles
            metrics["_center"] = quantiles[0.5]
            out[name] = metrics
            continue
        quantiles = quantiles_for_evaluator(
            evaluator, batch, levels, query_chunk_size=args.query_chunk_size
        )
        metrics = metrics_from_quantiles(quantiles, target, coverages=args.coverages)
        metrics["nll"] = (
            maybe_nll_for_system(evaluator, batch, target) if args.include_nll else None
        )
        metrics["_quantiles"] = quantiles
        metrics["_center"] = quantiles[0.5]
        out[name] = metrics
    if "Bootstrap" in selected_methods:
        bq = bootstrap_quantiles_chunked(
            batch,
            levels,
            device=args.device,
            n_estimators=args.n_estimators,
            repeats=args.bootstrap_repeats,
            seed=bootstrap_seed,
            query_chunk_size=args.query_chunk_size,
        )
        boot_metrics = metrics_from_quantiles(bq, target, coverages=args.coverages)
        boot_metrics["nll"] = None
        boot_metrics["_quantiles"] = bq
        boot_metrics["_center"] = bq[0.5]
        out["Bootstrap"] = boot_metrics
    if "AMP" in selected_methods:
        aq = amp_quantiles_chunked(
            batch,
            levels,
            device=args.device,
            n_estimators=args.n_estimators,
            seed=amp_seed,
            query_chunk_size=args.query_chunk_size,
            b_chains=args.amp_b,
            n_forward=args.amp_n,
            rho=args.amp_rho,
            grid_size=args.amp_grid_size,
        )
        amp_metrics = metrics_from_quantiles(aq, target, coverages=args.coverages)
        amp_metrics.update(
            {
                "nll": None,
                "amp_B": int(args.amp_b),
                "amp_N": int(args.amp_n),
                "amp_rho": float(args.amp_rho),
                "amp_grid_size": int(args.amp_grid_size),
                "amp_target": "conditional_mean",
                "_quantiles": aq,
                "_center": aq[0.5],
            }
        )
        out["AMP"] = amp_metrics
    return out


def scale_for_coverage(
    quantiles: dict[float, np.ndarray], target: np.ndarray, coverage: float
) -> float:
    center = np.asarray(quantiles[0.5], dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    lower = np.asarray(quantiles[(1.0 - coverage) / 2.0], dtype=np.float64)
    upper = np.asarray(quantiles[1.0 - (1.0 - coverage) / 2.0], dtype=np.float64)
    left = np.maximum(center - lower, 1e-12)
    right = np.maximum(upper - center, 1e-12)
    required = np.ones_like(target, dtype=np.float64)
    below = target < center
    above = target > center
    required[below] = (center[below] - target[below]) / left[below]
    required[above] = (target[above] - center[above]) / right[above]
    return float(np.quantile(required, coverage))


def official_fold_indices(task_id: int, fold: int) -> tuple[np.ndarray, np.ndarray]:
    task = openml.tasks.get_task(int(task_id), download_splits=True)
    train_idx, test_idx = task.get_train_test_split_indices(
        repeat=0, fold=int(fold), sample=0
    )
    return (np.asarray(train_idx, dtype=int), np.asarray(test_idx, dtype=int))


def validate_split(
    entry: CC18Entry, train_idx: np.ndarray, test_idx: np.ndarray
) -> None:
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError(f"Empty official split for task {entry.task_id}.")
    if train_idx.min() < 0 or test_idx.min() < 0:
        raise ValueError(f"Negative official split index for task {entry.task_id}.")
    if train_idx.max() >= entry.rows or test_idx.max() >= entry.rows:
        raise ValueError(
            f"Official split index exceeds cached rows for task {entry.task_id}."
        )
    overlap = np.intersect1d(train_idx, test_idx)
    if overlap.size:
        raise ValueError(
            f"Official train/test overlap for task {entry.task_id}, fold has {overlap.size}."
        )
    if len(train_idx) + len(test_idx) != entry.rows:
        raise ValueError(
            f"Official fold does not cover all rows for task {entry.task_id}: {len(train_idx)}+{len(test_idx)} != {entry.rows}."
        )


def build_official_batch(
    *,
    frame: pd.DataFrame,
    numeric_view: np.ndarray,
    entry: CC18Entry,
    fold: int,
    oracle_repeat: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    seed: int,
) -> tuple[EpiRegressorBatch, dict[str, Any]]:
    row_rng = _rng(seed, 2)
    target_rng = _rng(seed, 4)
    noise_rng = _rng(seed, 5)
    mapping = str(row_rng.choice(("tanh", "rff", "gp", "forest")))
    base_target = _mapped_node(row_rng, numeric_view, mapping)
    _require_finite(base_target, "official_clean_nonfinite_base_target")
    target_regime = str(target_rng.choice(TARGET_REGIMES, p=TARGET_WEIGHTS))
    noise_regime = str(noise_rng.choice(NOISE_REGIMES, p=NOISE_WEIGHTS))
    f_all, amplitude, offset, levels, reference_scale = _apply_target_regime(
        target_rng, base_target, target_regime
    )
    noise, noise_scale = _sample_noise(
        noise_rng, numeric_view[train_idx], noise_regime, reference_scale
    )
    f_context = f_all[train_idx].astype(np.float32)
    f_query = f_all[test_idx].astype(np.float32)
    y_context = f_context + noise
    _require_finite(f_context, "official_clean_nonfinite_f_context")
    _require_finite(f_query, "official_clean_nonfinite_f_query")
    _require_finite(y_context, "official_clean_nonfinite_y_context")
    X_context = frame.iloc[train_idx].reset_index(drop=True)
    X_query = frame.iloc[test_idx].reset_index(drop=True)
    nonnumeric_columns = [
        str(column)
        for column in frame.columns
        if not pd.api.types.is_numeric_dtype(frame[column])
    ]
    metadata = {
        "suite": "cc18_official_clean",
        "task_id": int(entry.task_id),
        "dataset": entry.dataset,
        "source_task_id": int(entry.task_id),
        "source_dataset": entry.dataset,
        "fold": int(fold),
        "oracle_repeat": int(oracle_repeat),
        "oracle_seed": int(seed),
        "n_context": int(len(train_idx)),
        "n_query": int(len(test_idx)),
        "n_features": int(frame.shape[1]),
        "source_rows": int(entry.rows),
        "source_features": int(entry.features),
        "numeric_view_features": int(numeric_view.shape[1]),
        "target_regime": target_regime,
        "noise_regime": noise_regime,
        "target_mapping": mapping,
        "oracle_uses_all_encoded_features": True,
        "active_encoded_features": int(numeric_view.shape[1]),
        "latent_amplitude": float(amplitude),
        "latent_offset": float(offset),
        "target_levels": None if levels is None else int(levels),
        "noise_scale": float(noise_scale),
        "noise_sample_mean": float(np.mean(noise)),
        "noise_sample_std": float(np.std(noise)),
        "noise_max_abs": float(np.max(np.abs(noise))),
        "latent_context_std": float(np.std(f_context)),
        "latent_query_std": float(np.std(f_query)),
        "official_openml_fold": True,
        "official_repeat": 0,
        "official_sample": 0,
        "full_train_fold_context": True,
        "full_test_fold_query": True,
        "row_sampling": False,
        "feature_sampling": False,
        "padding_features": 0,
        "irrelevant_features": 0,
        "duplicate_features": 0,
        "missing_injection": 0.0,
        "random_embedding": False,
        "deterministic_one_hot_target_encoding": True,
        "independent_target_weight": 0.0,
        "independent_latent_scm_target": False,
        "nonnumeric_columns": len(nonnumeric_columns),
        "nonnumeric_column_names": ",".join(nonnumeric_columns[:50]),
    }
    return (
        EpiRegressorBatch(
            X_context_raw=X_context,
            y_context_noisy_raw=y_context,
            X_query_raw=X_query,
            f_query_oracle_raw=f_query,
        ),
        metadata,
    )


def row_from_metrics(
    *, metadata: dict[str, Any], system: str, metrics: dict[str, Any]
) -> dict[str, Any]:
    quantiles = metrics.get("_quantiles")
    row = {
        **metadata,
        "system": system,
        **{key: value for key, value in metrics.items() if not key.startswith("_")},
    }
    if isinstance(quantiles, dict):
        row["scale_for_95"] = scale_for_coverage(
            quantiles, np.asarray(metadata["_target"], dtype=np.float32), 0.95
        )
    else:
        row["scale_for_95"] = None
    row.pop("_target", None)
    return row


def clean_rows_for_output(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return rows_without_arrays(rows)


def ensure_no_bad_values(rows: list[dict[str, Any]]) -> None:
    for row in clean_rows_for_output(rows):
        for key, value in row.items():
            if isinstance(value, (float, np.floating)) and (
                not math.isfinite(float(value))
            ):
                if key == "nll":
                    continue
                raise ValueError(f"Non-finite metric {key}={value} in row {row}")


def group_mean_intervals(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    """Paper CP and IL for one method, with one vote per task/fold/oracle repeat."""
    if not rows:
        return {"n_groups": 0, "n_query_total": 0}
    if len({group_key_from_row(row) for row in rows}) != len(rows):
        raise ValueError("Duplicate CC18 task/fold/oracle group for the same method.")
    metrics = {
        key: math.fsum(float(row[key]) for row in rows) / len(rows)
        for key in rows[0]
        if key.startswith(("coverage_", "length_"))
    }
    return {
        **metrics,
        "n_groups": len(rows),
        "n_query_total": sum(int(row["n_query"]) for row in rows),
    }


def weighted_metrics(selected: list[dict[str, Any]]) -> dict[str, float | None]:
    weights = np.asarray([float(row["n_query"]) for row in selected], dtype=np.float64)
    total = float(np.sum(weights))
    if total <= 0:
        return {}
    metric_names = [
        key
        for key in selected[0]
        if key.startswith("coverage_")
        or key.startswith("abs_cov_error_")
        or key.startswith("length_")
        or key.startswith("interval_score_")
        or (key == "scale_for_95")
    ]
    out: dict[str, float | None] = {}
    for metric in sorted(metric_names):
        values = np.asarray([float(row[metric]) for row in selected], dtype=np.float64)
        if np.all(np.isfinite(values)):
            out[metric] = float(np.sum(weights * values) / total)
        else:
            out[metric] = None
    if all(("median_rmse" in row for row in selected)):
        rmse = np.asarray(
            [float(row["median_rmse"]) for row in selected], dtype=np.float64
        )
        out["median_rmse"] = float(np.sqrt(np.sum(weights * rmse**2) / total))
    out["n_groups"] = float(len(selected))
    out["n_query_total"] = float(total)
    return out


def method_order(
    rows: list[dict[str, Any]], methods: tuple[str, ...] | None = None
) -> tuple[str, ...]:
    if methods is not None:
        return methods
    return tuple(
        dict.fromkeys((str(row["system"]) for row in clean_rows_for_output(rows)))
    )


def summarize_cc18(
    rows: list[dict[str, Any]], methods: tuple[str, ...] | None = None
) -> dict[str, Any]:
    clean = clean_rows_for_output(rows)
    active_methods = method_order(clean, methods)
    summary: dict[str, Any] = {
        "overall": {},
        "by_dataset": {},
        "by_dataset_and_noise": {},
        "by_dataset_and_target": {},
        "overall_query_weighted": {},
    }
    for method in active_methods:
        selected = [row for row in clean if row["system"] == method]
        if selected:
            summary["overall"][method] = group_mean_intervals(selected)
            summary["overall_query_weighted"][method] = weighted_metrics(selected)
    datasets = sorted({str(row["dataset"]) for row in clean})
    for dataset in datasets:
        summary["by_dataset"][dataset] = {}
        for method in active_methods:
            selected = [
                row
                for row in clean
                if row["dataset"] == dataset and row["system"] == method
            ]
            if selected:
                summary["by_dataset"][dataset][method] = weighted_metrics(selected)
    for dataset in datasets:
        for regime_key, output_key in (
            ("noise_regime", "by_dataset_and_noise"),
            ("target_regime", "by_dataset_and_target"),
        ):
            regimes = sorted(
                {str(row[regime_key]) for row in clean if row["dataset"] == dataset}
            )
            for regime in regimes:
                group = f"{dataset}::{regime}"
                summary[output_key][group] = {}
                for method in active_methods:
                    selected = [
                        row
                        for row in clean
                        if row["dataset"] == dataset
                        and row[regime_key] == regime
                        and (row["system"] == method)
                    ]
                    if selected:
                        summary[output_key][group][method] = weighted_metrics(selected)
    return summary


# Keep the original import name for consumers of overall_query_weighted.
summarize_query_weighted = summarize_cc18


def write_fold_distribution(
    output_dir: Path, rows: list[dict[str, Any]], methods: tuple[str, ...] | None = None
) -> None:
    clean = clean_rows_for_output(rows)
    active_methods = method_order(clean, methods)
    out_rows: list[dict[str, Any]] = []
    for dataset in sorted({str(row["dataset"]) for row in clean}):
        for method in active_methods:
            selected = [
                row
                for row in clean
                if row["dataset"] == dataset and row["system"] == method
            ]
            if not selected:
                continue
            cov95 = np.asarray(
                [float(row["coverage_95"]) for row in selected], dtype=np.float64
            )
            out_rows.append(
                {
                    "dataset": dataset,
                    "system": method,
                    "groups": len(selected),
                    "coverage_95_mean": float(np.mean(cov95)),
                    "coverage_95_median": float(np.median(cov95)),
                    "coverage_95_q10": float(np.quantile(cov95, 0.1)),
                    "coverage_95_q90": float(np.quantile(cov95, 0.9)),
                    "coverage_95_min": float(np.min(cov95)),
                    "coverage_95_max": float(np.max(cov95)),
                }
            )
    write_csv_rows(output_dir / "fold_oracle_distribution.csv", out_rows)


def write_outputs(
    output_dir: Path,
    *,
    rows: list[dict[str, Any]],
    run_config: dict[str, Any],
    methods: tuple[str, ...] = METHODS,
    block: str = "cc18_official_clean",
) -> None:
    ensure_no_bad_values(rows)
    atomic_write_json(output_dir / "run_config.json", run_config)
    atomic_write_csv_rows(output_dir / "raw_metrics.csv", rows)
    paired = validate_paired_keys(
        rows,
        key_fields=("task_id", "dataset", "fold", "oracle_repeat"),
        methods=methods,
    )
    atomic_write_json(output_dir / "paired_validation.json", paired)
    if not paired["ok"]:
        raise RuntimeError(
            f"Paired-key validation failed: {paired['bad_examples'][:3]}"
        )
    summary = summarize_cc18(rows, methods)
    atomic_write_json(output_dir / "summary.json", summary)
    write_fold_distribution(output_dir, rows, methods)
    write_status(
        output_dir,
        block,
        "finished",
        rows=len(rows),
        groups=paired["groups"],
    )


def selected_entries(pool: CC18XPool, task_limit: int | None) -> list[CC18Entry]:
    entries = sorted(pool.entries, key=lambda entry: (entry.dataset, entry.task_id))
    if task_limit is not None:
        entries = entries[: max(0, int(task_limit))]
    return entries


def group_key_from_row(row: dict[str, Any]) -> tuple[int, str, int, int]:
    return (
        int(row["task_id"]),
        str(row["dataset"]),
        int(row["fold"]),
        int(row["oracle_repeat"]),
    )


def completed_group_keys(
    rows: list[dict[str, Any]], *, methods: tuple[str, ...] = METHODS
) -> set[tuple[int, str, int, int]]:
    grouped: dict[tuple[int, str, int, int], set[str]] = {}
    for row in clean_rows_for_output(rows):
        grouped.setdefault(group_key_from_row(row), set()).add(str(row["system"]))
    expected = set(methods)
    return {key for key, systems in grouped.items() if systems == expected}


def load_resume_rows(output_dir: Path) -> list[dict[str, Any]]:
    final_rows = read_csv_rows(output_dir / "raw_metrics.csv")
    if final_rows:
        return final_rows
    return read_csv_rows(output_dir / "raw_metrics.partial.csv")


def write_partial_checkpoint(
    output_dir: Path,
    *,
    rows: list[dict[str, Any]],
    run_config: dict[str, Any],
    methods: tuple[str, ...] = METHODS,
) -> None:
    clean = clean_rows_for_output(rows)
    ensure_no_bad_values(clean)
    atomic_write_json(output_dir / "run_config.json", run_config)
    if not clean:
        atomic_write_json(output_dir / "summary.partial.json", {})
        atomic_write_json(
            output_dir / "paired_validation.partial.json",
            {
                "ok": True,
                "key_fields": ["task_id", "dataset", "fold", "oracle_repeat"],
                "groups": 0,
                "bad_count": 0,
                "bad_examples": [],
            },
        )
        return
    atomic_write_csv_rows(output_dir / "raw_metrics.partial.csv", clean)
    paired = validate_paired_keys(
        clean,
        key_fields=("task_id", "dataset", "fold", "oracle_repeat"),
        methods=methods,
    )
    atomic_write_json(output_dir / "paired_validation.partial.json", paired)
    summary = summarize_cc18(clean, methods)
    atomic_write_json(output_dir / "summary.partial.json", summary)


def main() -> None:
    args = parse_args()
    set_telemetry_off()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures_path = args.output_dir / "failure_records.json"
    if not failures_path.exists():
        write_json(failures_path, [])
    write_status(args.output_dir, "cc18_official_clean", "running", completed_groups=0)
    if not args.real_x_cache.exists():
        raise FileNotFoundError(f"CC18 real-X cache not found: {args.real_x_cache}")
    selected = read_json(args.selected_systems)
    methods = tuple(args.methods)
    evaluators = build_evaluators(
        selected,
        device=args.device,
        n_estimators=args.n_estimators,
        seed=args.seed,
        methods=methods,
    )
    pool = CC18XPool(args.real_x_cache, split="audit")
    entries = selected_entries(pool, args.task_limit)
    fold_count = min(int(args.folds), int(args.fold_limit or args.folds))
    repeat_count = min(
        int(args.oracle_repeats), int(args.oracle_repeat_limit or args.oracle_repeats)
    )
    total_groups = len(entries) * fold_count * repeat_count
    rows: list[dict[str, Any]] = (
        load_resume_rows(args.output_dir) if args.resume else []
    )
    failures: list[dict[str, Any]] = (
        read_json(failures_path) if failures_path.exists() else []
    )
    completed_keys = completed_group_keys(rows, methods=methods)
    completed_groups = len(completed_keys)
    run_config = {
        "seed": args.seed,
        "base_seed": args.seed + args.base_seed_offset,
        "real_x_cache": str(args.real_x_cache),
        "real_x_split": "audit",
        "openml_official_folds": True,
        "folds": fold_count,
        "oracle_repeats": repeat_count,
        "task_limit": args.task_limit,
        "fold_limit": args.fold_limit,
        "oracle_repeat_limit": args.oracle_repeat_limit,
        "bootstrap_repeats": args.bootstrap_repeats,
        "n_estimators": args.n_estimators,
        "query_chunk_size": args.query_chunk_size,
        "device": args.device,
        "include_nll": bool(args.include_nll),
        "resume": bool(args.resume),
        "amp_b": args.amp_b,
        "amp_n": args.amp_n,
        "amp_rho": args.amp_rho,
        "amp_grid_size": args.amp_grid_size,
        "selected_systems": str(args.selected_systems),
        "methods": list(methods),
        "active_methods": list(methods),
        "coverages": list(args.coverages),
        "no_row_sampling": True,
        "no_feature_sampling": True,
        "full_train_fold_context": True,
        "full_test_fold_query": True,
    }
    write_partial_checkpoint(
        args.output_dir, rows=rows, run_config=run_config, methods=methods
    )
    try:
        for task_position, entry in enumerate(entries):
            frame = pool._load(entry)
            if frame.shape != (entry.rows, entry.features):
                raise ValueError(
                    f"Cached shape mismatch for task {entry.task_id}: {frame.shape} != {(entry.rows, entry.features)}"
                )
            numeric_view = deterministic_numeric_view(frame)
            for fold in range(fold_count):
                train_idx, test_idx = official_fold_indices(entry.task_id, fold)
                validate_split(entry, train_idx, test_idx)
                for oracle_repeat in range(repeat_count):
                    key = (
                        int(entry.task_id),
                        entry.dataset,
                        int(fold),
                        int(oracle_repeat),
                    )
                    if key in completed_keys:
                        write_status(
                            args.output_dir,
                            "cc18_official_clean",
                            "running",
                            completed_groups=completed_groups,
                            total_groups=total_groups,
                            current_dataset=entry.dataset,
                            current_task_id=int(entry.task_id),
                            current_fold=int(fold),
                            current_oracle_repeat=int(oracle_repeat),
                            rows=len(rows),
                            resume_skipped=True,
                        )
                        continue
                    oracle_seed = (
                        int(args.seed)
                        + int(args.base_seed_offset)
                        + 1000003 * int(entry.task_id)
                        + 10007 * int(fold)
                        + 101 * int(oracle_repeat)
                    )
                    batch, metadata = build_official_batch(
                        frame=frame,
                        numeric_view=numeric_view,
                        entry=entry,
                        fold=fold,
                        oracle_repeat=oracle_repeat,
                        train_idx=train_idx,
                        test_idx=test_idx,
                        seed=oracle_seed,
                    )
                    result = evaluate_official_batch(
                        batch,
                        evaluators,
                        args=args,
                        bootstrap_seed=oracle_seed + 800000000,
                        amp_seed=oracle_seed + 900000000,
                    )
                    for system, metrics in result.items():
                        row_metadata = {**metadata, "_target": batch.f_query_oracle_raw}
                        rows.append(
                            row_from_metrics(
                                metadata=row_metadata, system=system, metrics=metrics
                            )
                        )
                    completed_keys.add(key)
                    completed_groups += 1
                    write_partial_checkpoint(
                        args.output_dir,
                        rows=rows,
                        run_config=run_config,
                        methods=methods,
                    )
                    write_status(
                        args.output_dir,
                        "cc18_official_clean",
                        "running",
                        completed_groups=completed_groups,
                        total_groups=total_groups,
                        current_dataset=entry.dataset,
                        current_task_id=int(entry.task_id),
                        current_fold=int(fold),
                        current_oracle_repeat=int(oracle_repeat),
                        rows=len(rows),
                    )
            write_json(
                args.output_dir / "progress.json",
                {
                    "completed_task_position": task_position,
                    "completed_dataset": entry.dataset,
                    "completed_task_id": int(entry.task_id),
                    "completed_groups": completed_groups,
                    "total_groups": total_groups,
                },
            )
        write_outputs(
            args.output_dir, rows=rows, run_config=run_config, methods=methods
        )
    except BaseException as exc:
        failure = {
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "completed_groups": completed_groups,
            "total_groups": total_groups,
            "rows": len(rows),
        }
        failures.append(failure)
        write_json(failures_path, failures)
        if rows:
            write_partial_checkpoint(
                args.output_dir, rows=rows, run_config=run_config, methods=methods
            )
        write_status(
            args.output_dir,
            "cc18_official_clean",
            "failed",
            completed_groups=completed_groups,
            total_groups=total_groups,
            rows=len(rows),
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise


if __name__ == "__main__":
    main()
