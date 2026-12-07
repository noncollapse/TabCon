from __future__ import annotations
import csv
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import norm
from tabcon.metrics import central_interval_score

METHODS: tuple[str, ...] = ("Linear-Wald-HC3", "RFF-Wald-HC3")
COVERAGES: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95, 0.99)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def stable_seed(*parts: Any) -> int:
    payload = "\x1f".join((str(part) for part in parts)).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") % (2**32 - 1)


def quantile_levels(coverages: Iterable[float] = COVERAGES) -> list[float]:
    levels = {0.5}
    for coverage in coverages:
        alpha = 1.0 - float(coverage)
        levels.add(alpha / 2.0)
        levels.add(1.0 - alpha / 2.0)
    return sorted(levels)


def metrics_from_quantiles(
    quantiles: dict[float, np.ndarray],
    target: np.ndarray,
    *,
    coverages: Iterable[float] = COVERAGES,
) -> dict[str, float]:
    target = np.asarray(target, dtype=np.float64)
    center = np.asarray(quantiles[0.5], dtype=np.float64)
    out: dict[str, float] = {
        "median_rmse": float(np.sqrt(np.mean((center - target) ** 2))),
        "mean_rmse": float(np.sqrt(np.mean((center - target) ** 2))),
    }
    for coverage in coverages:
        coverage = float(coverage)
        alpha = 1.0 - coverage
        suffix = int(round(100.0 * coverage))
        lower = np.asarray(quantiles[alpha / 2.0], dtype=np.float64)
        upper = np.asarray(quantiles[1.0 - alpha / 2.0], dtype=np.float64)
        covered = (target >= lower) & (target <= upper)
        out[f"coverage_{suffix}"] = float(np.mean(covered))
        out[f"abs_cov_error_{suffix}"] = abs(out[f"coverage_{suffix}"] - coverage)
        out[f"length_{suffix}"] = float(np.mean(upper - lower))
        out[f"interval_score_{suffix}"] = central_interval_score(
            lower, upper, target, coverage
        )
    return out


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_status(output_dir: Path, block: str, status: str, **extra: Any) -> None:
    write_json(
        output_dir / "status.json",
        {"block": block, "status": status, "updated_at": now_iso(), **extra},
    )


def clean_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            key: value
            for key, value in row.items()
            if not key.startswith("_") and (not isinstance(value, (np.ndarray, dict)))
        }
        for row in rows
    ]


def write_csv_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    rows = clean_rows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fieldnames = sorted({key for row in rows for key in row})
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def ensure_finite_rows(rows: Sequence[dict[str, Any]]) -> None:
    for row in clean_rows(rows):
        for key, value in row.items():
            if isinstance(value, (float, np.floating)) and (
                not math.isfinite(float(value))
            ):
                raise ValueError(f"Non-finite value {key}={value} in row {row}")


def validate_paired_keys(
    rows: Sequence[dict[str, Any]],
    *,
    key_fields: Sequence[str],
    methods: Sequence[str] = METHODS,
) -> dict[str, Any]:
    expected = set(methods)
    groups: dict[tuple[Any, ...], set[str]] = {}
    for row in clean_rows(rows):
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


def _mean_numeric(values: Iterable[Any]) -> float | None:
    finite = [
        float(value)
        for value in values
        if value is not None
        and value != ""
        and isinstance(value, (int, float, np.integer, np.floating))
        and math.isfinite(float(value))
    ]
    return float(np.mean(finite)) if finite else None


def summarize_rows(
    rows: Sequence[dict[str, Any]], *, group_fields: Sequence[str]
) -> dict[str, Any]:
    rows = clean_rows(rows)
    excluded = set(group_fields) | {"system", "method", "head"}
    metric_keys = sorted(
        {
            key
            for row in rows
            for key, value in row.items()
            if key not in excluded
            and isinstance(value, (int, float, np.integer, np.floating))
        }
    )
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        group = "::".join((str(row[field]) for field in group_fields))
        grouped.setdefault(group, {}).setdefault(str(row["system"]), []).append(row)
    return {
        group: {
            method: {
                metric: _mean_numeric((row.get(metric) for row in selected))
                for metric in metric_keys
            }
            for method, selected in by_method.items()
        }
        for group, by_method in grouped.items()
    }


def write_block_outputs(
    output_dir: Path,
    *,
    block: str,
    rows: Sequence[dict[str, Any]],
    key_fields: Sequence[str],
    group_fields: Sequence[str],
    run_config: dict[str, Any],
    methods: Sequence[str] = METHODS,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_finite_rows(rows)
    write_json(output_dir / "run_config.json", run_config)
    write_csv_rows(output_dir / "raw_metrics.csv", rows)
    write_json(
        output_dir / "summary.json", summarize_rows(rows, group_fields=group_fields)
    )
    paired = validate_paired_keys(rows, key_fields=key_fields, methods=methods)
    write_json(output_dir / "paired_validation.json", paired)
    if not paired["ok"]:
        raise RuntimeError(f"Pairing failed for {block}: {paired['bad_examples'][:3]}")
    write_status(
        output_dir,
        block,
        "finished",
        rows=len(rows),
        groups=paired["groups"],
        paired=True,
    )


def take_rows(values: Any, indices: np.ndarray) -> Any:
    return values.iloc[indices] if hasattr(values, "iloc") else values[indices]


@dataclass
class ContextFeatureEncoder:
    columns: list[Any]
    numeric_columns: list[Any]
    categorical_columns: list[Any]
    medians: dict[Any, float]
    scales: dict[Any, float]
    categories: dict[Any, list[str]]
    array_input: bool

    @classmethod
    def fit(cls, values: Any) -> "ContextFeatureEncoder":
        if isinstance(values, pd.DataFrame):
            frame = values.copy()
            columns = list(frame.columns)
            numeric_columns = [
                column
                for column in columns
                if pd.api.types.is_numeric_dtype(frame[column])
            ]
            categorical_columns = [
                column for column in columns if column not in numeric_columns
            ]
            array_input = False
        else:
            array = np.asarray(values)
            if array.ndim != 2:
                raise ValueError(
                    f"Expected a 2-D feature array, got shape {array.shape}."
                )
            frame = pd.DataFrame(array)
            columns = list(frame.columns)
            numeric_columns = columns
            categorical_columns = []
            array_input = True
        medians: dict[Any, float] = {}
        scales: dict[Any, float] = {}
        categories: dict[Any, list[str]] = {}
        for column in numeric_columns:
            numeric = pd.to_numeric(frame[column], errors="coerce").to_numpy(
                dtype=float
            )
            finite = numeric[np.isfinite(numeric)]
            median = float(np.median(finite)) if finite.size else 0.0
            if finite.size:
                q25, q75 = np.percentile(finite, [25.0, 75.0])
                robust_scale = float((q75 - q25) / 1.349)
                fallback = float(np.std(finite))
                scale = robust_scale if robust_scale > 1e-08 else fallback
                if not math.isfinite(scale) or scale <= 1e-08:
                    scale = 1.0
            else:
                scale = 1.0
            medians[column] = median
            scales[column] = scale
        for column in categorical_columns:
            strings = frame[column].astype("string").fillna("__MISSING__").astype(str)
            categories[column] = sorted(strings.unique().tolist())
        return cls(
            columns=columns,
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
            medians=medians,
            scales=scales,
            categories=categories,
            array_input=array_input,
        )

    def transform(self, values: Any) -> np.ndarray:
        if self.array_input:
            frame = pd.DataFrame(np.asarray(values), columns=self.columns)
        elif isinstance(values, pd.DataFrame):
            frame = values.loc[:, self.columns].copy()
        else:
            frame = pd.DataFrame(np.asarray(values), columns=self.columns)
        encoded: list[np.ndarray] = []
        for column in self.numeric_columns:
            numeric = pd.to_numeric(frame[column], errors="coerce").to_numpy(
                dtype=float
            )
            numeric = np.where(np.isfinite(numeric), numeric, self.medians[column])
            encoded.append((numeric - self.medians[column]) / self.scales[column])
        for column in self.categorical_columns:
            strings = frame[column].astype("string").fillna("__MISSING__").astype(str)
            for category in self.categories[column][1:]:
                encoded.append((strings == category).to_numpy(dtype=float))
        if not encoded:
            return np.empty((len(frame), 0), dtype=np.float64)
        matrix = np.column_stack(encoded).astype(np.float64, copy=False)
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Encoded feature matrix contains non-finite values.")
        return matrix


def _drop_constant_columns(
    context: np.ndarray, query: np.ndarray, *, threshold: float = 1e-12
) -> tuple[np.ndarray, np.ndarray, int]:
    if context.shape[1] == 0:
        return (context, query, 0)
    scale = np.std(context, axis=0)
    keep = np.isfinite(scale) & (scale > threshold)
    return (context[:, keep], query[:, keep], int(np.sum(~keep)))


def _rank_adaptive_projection(
    context: np.ndarray, query: np.ndarray, *, min_residual_df: int
) -> tuple[np.ndarray, np.ndarray, bool, int]:
    max_features = max(1, context.shape[0] - int(min_residual_df) - 1)
    if context.shape[1] <= max_features:
        return (context, query, False, context.shape[1])
    centered = context - np.mean(context, axis=0, keepdims=True)
    _, _, right = np.linalg.svd(centered, full_matrices=False)
    projection = right[:max_features].T
    return (context @ projection, query @ projection, True, max_features)


def _median_distance_bandwidth(context: np.ndarray, *, seed: int) -> float:
    if context.shape[1] == 0:
        return 1.0
    if len(context) > 512:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(len(context), size=512, replace=False))
        sample = context[indices]
    else:
        sample = context
    distances = pdist(sample, metric="euclidean")
    positive = distances[np.isfinite(distances) & (distances > 1e-12)]
    if not positive.size:
        return 1.0
    bandwidth = float(np.median(positive))
    return bandwidth if math.isfinite(bandwidth) and bandwidth > 1e-12 else 1.0


@dataclass
class PreparedWaldDesign:
    method: str
    context_design: np.ndarray
    query_design: np.ndarray
    bread: np.ndarray
    leverage: np.ndarray
    effective_rank: int
    condition_number: float
    basis_dimension: int
    encoded_dimension: int
    dropped_constant_features: int
    rank_adaptive_projection: bool
    residual_df: int
    rff_bandwidth: float | None
    svd_rcond: float
    preparation_seconds: float

    @classmethod
    def prepare(
        cls,
        method: str,
        X_context: Any,
        X_query: Any,
        *,
        seed: int,
        rff_features: int = 64,
        min_residual_df: int = 8,
        svd_rcond: float = 1e-08,
    ) -> "PreparedWaldDesign":
        started = time.perf_counter()
        encoder = ContextFeatureEncoder.fit(X_context)
        context = encoder.transform(X_context)
        query = encoder.transform(X_query)
        context, query, dropped = _drop_constant_columns(context, query)
        encoded_dimension = int(context.shape[1])
        bandwidth: float | None = None
        projected = False
        if method == "Linear-Wald-HC3":
            basis_context, basis_query, projected, basis_dimension = (
                _rank_adaptive_projection(
                    context, query, min_residual_df=min_residual_df
                )
            )
        elif method == "RFF-Wald-HC3":
            bandwidth = _median_distance_bandwidth(context, seed=seed)
            max_basis = max(1, len(context) - int(min_residual_df) - 1)
            sample_cap = max(4, len(context) // 4)
            intrinsic_cap = max(4, 8 * max(1, context.shape[1]))
            basis_dimension = max(
                1, min(int(rff_features), max_basis, sample_cap, intrinsic_cap)
            )
            rng = np.random.default_rng(seed)
            if context.shape[1] == 0:
                basis_context = np.zeros(
                    (len(context), basis_dimension), dtype=np.float64
                )
                basis_query = np.zeros((len(query), basis_dimension), dtype=np.float64)
            else:
                frequencies = rng.normal(
                    loc=0.0,
                    scale=1.0 / bandwidth,
                    size=(context.shape[1], basis_dimension),
                )
                phases = rng.uniform(0.0, 2.0 * np.pi, size=basis_dimension)
                factor = math.sqrt(2.0 / basis_dimension)
                basis_context = factor * np.cos(context @ frequencies + phases)
                basis_query = factor * np.cos(query @ frequencies + phases)
        else:
            raise ValueError(f"Unknown Wald method {method!r}.")
        context_design = np.column_stack(
            [np.ones(len(basis_context), dtype=np.float64), basis_context]
        )
        query_design = np.column_stack(
            [np.ones(len(basis_query), dtype=np.float64), basis_query]
        )
        _, singular_values, right = np.linalg.svd(context_design, full_matrices=False)
        machine_tolerance = (
            max(context_design.shape)
            * np.finfo(np.float64).eps
            * max(float(singular_values[0]), 1.0)
        )
        tolerance = max(
            machine_tolerance, float(svd_rcond) * max(float(singular_values[0]), 1.0)
        )
        keep = singular_values > tolerance
        rank = int(np.sum(keep))
        if rank == 0:
            raise ValueError("Wald design has zero effective rank.")
        right_kept = right[keep].T
        kept_values = singular_values[keep]
        bread = right_kept / kept_values**2 @ right_kept.T
        leverage = np.einsum(
            "ij,jk,ik->i", context_design, bread, context_design, optimize=True
        )
        leverage = np.clip(leverage, 0.0, 1.0)
        residual_df = int(len(context_design) - rank)
        if residual_df < 1:
            raise ValueError(
                f"Wald design has no residual degrees of freedom: n={len(context_design)}, rank={rank}."
            )
        condition_number = float(kept_values[0] / kept_values[-1])
        return cls(
            method=method,
            context_design=context_design,
            query_design=query_design,
            bread=bread,
            leverage=leverage,
            effective_rank=rank,
            condition_number=condition_number,
            basis_dimension=int(basis_dimension),
            encoded_dimension=encoded_dimension,
            dropped_constant_features=dropped,
            rank_adaptive_projection=projected,
            residual_df=residual_df,
            rff_bandwidth=bandwidth,
            svd_rcond=float(svd_rcond),
            preparation_seconds=time.perf_counter() - started,
        )

    def fit_predict(
        self, y_context: np.ndarray, *, coverages: Iterable[float] = COVERAGES
    ) -> tuple[dict[float, np.ndarray], dict[str, Any]]:
        y = np.asarray(y_context, dtype=np.float64).reshape(-1)
        if len(y) != len(self.context_design):
            raise ValueError(
                "Context response length does not match the prepared design."
            )
        fit_started = time.perf_counter()
        beta = self.bread @ (self.context_design.T @ y)
        fitted = self.context_design @ beta
        residual = y - fitted
        denominator = np.maximum(1.0 - self.leverage, 1e-08)
        hc3_weights = (residual / denominator) ** 2
        meat = self.context_design.T @ (self.context_design * hc3_weights[:, None])
        covariance = self.bread @ meat @ self.bread
        covariance = 0.5 * (covariance + covariance.T)
        fit_seconds = time.perf_counter() - fit_started
        predict_started = time.perf_counter()
        center = self.query_design @ beta
        variance = np.einsum(
            "ij,jk,ik->i",
            self.query_design,
            covariance,
            self.query_design,
            optimize=True,
        )
        variance = np.maximum(variance, 0.0)
        standard_error = np.sqrt(variance)
        levels = quantile_levels(coverages)
        quantiles = {
            level: center + float(norm.ppf(level)) * standard_error for level in levels
        }
        predict_seconds = time.perf_counter() - predict_started
        diagnostics: dict[str, Any] = {
            "effective_rank": self.effective_rank,
            "residual_df": self.residual_df,
            "condition_number": self.condition_number,
            "basis_dimension": self.basis_dimension,
            "encoded_dimension": self.encoded_dimension,
            "dropped_constant_features": self.dropped_constant_features,
            "rank_adaptive_projection": self.rank_adaptive_projection,
            "rff_bandwidth": self.rff_bandwidth,
            "svd_rcond": self.svd_rcond,
            "max_leverage": float(np.max(self.leverage)),
            "mean_leverage": float(np.mean(self.leverage)),
            "mean_standard_error": float(np.mean(standard_error)),
            "median_standard_error": float(np.median(standard_error)),
            "preparation_seconds": self.preparation_seconds,
            "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds,
            "total_seconds": self.preparation_seconds + fit_seconds + predict_seconds,
            "ci_target": "latent_conditional_mean_f",
            "observation_noise_added_to_interval": False,
            "covariance": "HC3",
            "pointwise_interval": True,
        }
        if not all((np.all(np.isfinite(value)) for value in quantiles.values())):
            raise ValueError("Wald prediction produced non-finite quantiles.")
        return (quantiles, diagnostics)


def evaluate_batch(
    batch: Any,
    *,
    seed: int,
    methods: Sequence[str] = METHODS,
    coverages: Iterable[float] = COVERAGES,
    rff_features: int = 64,
    min_residual_df: int = 8,
    svd_rcond: float = 1e-08,
    prepared: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    target = np.asarray(batch.f_query_oracle_raw, dtype=np.float64)
    designs = {} if prepared is None else dict(prepared)
    results: dict[str, dict[str, Any]] = {}
    for method in methods:
        design = designs.get(method)
        if design is None:
            method_seed = stable_seed(seed, method)
            if method in METHODS:
                design = PreparedWaldDesign.prepare(
                    method,
                    batch.X_context_raw,
                    batch.X_query_raw,
                    seed=method_seed,
                    rff_features=rff_features,
                    min_residual_df=min_residual_df,
                    svd_rcond=svd_rcond,
                )
            else:
                raise ValueError(f"Unknown paper Wald method: {method!r}.")
            designs[method] = design
        quantiles, diagnostics = design.fit_predict(
            batch.y_context_noisy_raw, coverages=coverages
        )
        metrics: dict[str, Any] = metrics_from_quantiles(
            quantiles, target, coverages=coverages
        )
        metrics.update(diagnostics)
        metrics["_quantiles"] = quantiles
        metrics["_center"] = quantiles[0.5]
        results[method] = metrics
    return (results, designs)
