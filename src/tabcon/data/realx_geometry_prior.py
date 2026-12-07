"""General synthetic tabular geometry prior for conditional-mean UQ.

This module is intentionally independent of CC18/OpenML.  It samples synthetic
tables, latent functions, and noisy context labels while retaining task-level
metadata for deterministic, subgroup-aware evaluation.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from tabcon.models.epihead import EpiRegressorBatch

Split = Literal["train", "validation", "test"]

TRAIN_GEOMETRIES: tuple[str, ...] = (
    "independent_gaussian",
    "correlated_gaussian",
    "block_correlated",
    "low_rank",
    "anisotropic",
    "heavy_tailed",
    "skewed",
    "multimodal",
    "clustered",
    "near_collinear",
    "mixed_local_global",
    "sparse_latent",
)
FEATURE_TYPES: tuple[str, ...] = (
    "continuous",
    "binary",
    "sparse_binary",
    "categorical",
    "onehot",
    "ordinal",
    "mixed",
)
TRAIN_MAPPINGS: tuple[str, ...] = (
    "linear",
    "sparse_linear",
    "additive_nonlinear",
    "gam",
    "polynomial_interaction",
    "piecewise_smooth",
    "threshold",
    "forest",
    "gp",
    "rff",
    "random_nn",
    "monotone",
    "periodic",
    "localized_bumps",
    "latent_factor",
    "mixed_sparse_dense",
)
NOISE_FAMILIES: tuple[str, ...] = (
    "gaussian",
    "heteroscedastic",
    "student_t",
    "skewed",
    "mixture",
    "local_variance",
    "near_zero",
    "high_noise",
    "label_contamination",
    "regime_dependent",
)
FAN_IN_MODES: tuple[str, ...] = ("low", "medium", "all", "local_global")
TARGET_TRANSFORMS: tuple[str, ...] = (
    "regular",
    "bounded",
    "quantized",
    "heavy_tailed",
    "near_constant",
)



@dataclass(frozen=True)
class RealXGeometryTaskConfig:
    generator_version: str
    prior_config_version: str
    split: str
    n_context: int
    n_query: int
    n_features: int
    encoded_features: int
    cells: int
    geometry_family: str
    feature_type: str
    mapping_family: str
    mapping_complexity: float
    fan_in_mode: str
    fan_in: int
    informative_fraction: float
    nuisance_fraction: float
    covariance_strength: float
    noise_family: str
    noise_strength: float
    missingness_mechanism: str
    missing_fraction: float
    missing_indicators: bool
    outlier_rate: float
    label_contamination_rate: float
    near_duplicate_rate: float
    rare_subpopulation_fraction: float
    extrapolation_level: float
    target_transform: str
    target_amplitude: float
    target_offset: float
    target_context_std: float
    target_query_std: float
    context_y_std: float
    d_over_n: float
    resample_attempts: int


@dataclass(frozen=True)
class GeneratedRealXGeometryEpisode:
    batch: EpiRegressorBatch
    config: RealXGeometryTaskConfig
    seed: int

    def metadata(self) -> dict[str, Any]:
        return {"seed": int(self.seed), **asdict(self.config)}


def _rng(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(stream)]))


def _normalise_weights(items: tuple[str, ...], values: dict[str, float]) -> np.ndarray:
    weights = np.asarray([float(values[item]) for item in items], dtype=np.float64)
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError(f"Invalid weights for {items}.")
    return weights / weights.sum()


def _soft_clip(values: np.ndarray, limit: float = 10.0) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return limit * np.tanh(values / limit)


def _robust_standardize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    center = np.nanmedian(values, axis=0, keepdims=True)
    q75 = np.nanpercentile(values, 75.0, axis=0, keepdims=True)
    q25 = np.nanpercentile(values, 25.0, axis=0, keepdims=True)
    scale = (q75 - q25) / 1.349
    std = np.nanstd(values, axis=0, keepdims=True)
    scale = np.where(scale > 1e-6, scale, np.where(std > 1e-6, std, 1.0))
    return _soft_clip((values - center) / scale, 10.0)


def _require_finite(values: np.ndarray, reason: str) -> None:
    if not np.isfinite(np.asarray(values, dtype=np.float64)).all():
        raise ValueError(reason)


def _sample_log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def _sample_shape(
    rng: np.random.Generator,
    *,
    split: Split,
    context_min: int,
    context_max: int,
    query_choices: tuple[int, ...],
    feature_min: int,
    feature_max: int,
    cell_budget: int,
) -> tuple[int, int, int]:

    d_greater_than_n = bool(
        split in {"train", "validation", "test"} and rng.random() < 0.08
    )
    if d_greater_than_n:
        n_context = int(rng.integers(max(context_min, 8), min(context_max, 64) + 1))
        n_query = int(rng.choice(tuple(q for q in query_choices if q <= 128) or (32,)))
        lower = max(feature_min, n_context + 1)
        max_for_cells = max(1, cell_budget // (n_context + n_query))
        upper = min(feature_max, max_for_cells)
        if lower <= upper:
            return n_context, n_query, int(rng.integers(lower, upper + 1))

    if rng.random() < 0.55:
        n_context = int(
            np.exp(rng.uniform(np.log(context_min), np.log(context_max + 1)))
        )
    else:
        n_context = int(rng.integers(context_min, context_max + 1))
    n_query = int(rng.choice(query_choices))
    max_for_cells = max(1, cell_budget // (n_context + n_query))
    upper = max(feature_min, min(feature_max, max_for_cells))
    bucket = str(rng.choice(("low", "medium", "high"), p=(0.30, 0.40, 0.30)))
    bounds = {
        "low": (feature_min, min(20, upper)),
        "medium": (max(feature_min, 12), min(64, upper)),
        "high": (max(feature_min, 48), upper),
    }
    lower, bucket_upper = bounds[bucket]
    if lower > bucket_upper:
        lower, bucket_upper = feature_min, upper
    return n_context, n_query, int(rng.integers(lower, bucket_upper + 1))


def _continuous_geometry(
    rng: np.random.Generator,
    *,
    n_context: int,
    n_query: int,
    d: int,
    family: str,
    extrapolation_level: float,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    n_rows = n_context + n_query
    covariance_strength = 0.0
    meta: dict[str, Any] = {}
    if family == "independent_gaussian":
        values = rng.normal(size=(n_rows, d))
    elif family == "correlated_gaussian":
        covariance_strength = float(rng.uniform(0.15, 0.90))
        shared = rng.normal(size=(n_rows, 1))
        values = math.sqrt(covariance_strength) * shared + math.sqrt(
            1.0 - covariance_strength
        ) * rng.normal(size=(n_rows, d))
    elif family == "block_correlated":
        block_size = 1 if d == 1 else int(rng.integers(2, min(16, d) + 1))
        covariance_strength = float(rng.uniform(0.25, 0.90))
        values = rng.normal(size=(n_rows, d))
        for start in range(0, d, block_size):
            stop = min(d, start + block_size)
            shared = rng.normal(size=(n_rows, 1))
            values[:, start:stop] = math.sqrt(covariance_strength) * shared + math.sqrt(
                1.0 - covariance_strength
            ) * rng.normal(size=(n_rows, stop - start))
        meta["block_size"] = block_size
    elif family in {"low_rank", "sparse_latent"}:
        rank = int(rng.integers(2, max(3, min(24, d // 2) + 1)))
        covariance_strength = float(rng.uniform(0.65, 0.98))
        latent = rng.normal(size=(n_rows, rank))
        loadings = rng.normal(scale=1.0 / math.sqrt(rank), size=(rank, d))
        if family == "sparse_latent":
            mask = rng.random(size=loadings.shape) < rng.uniform(0.15, 0.45)
            loadings *= mask
        noise = rng.normal(
            scale=math.sqrt(max(1.0 - covariance_strength, 1e-4)),
            size=(n_rows, d),
        )
        values = latent @ loadings + noise
        meta["latent_rank"] = rank
    elif family == "anisotropic":
        scales = np.exp(rng.uniform(np.log(0.05), np.log(20.0), size=d))
        rng.shuffle(scales)
        values = rng.normal(size=(n_rows, d)) * scales
        meta["anisotropy_ratio"] = float(scales.max() / scales.min())
    elif family == "heavy_tailed":
        df = float(rng.uniform(2.2, 8.0))
        values = rng.standard_t(df, size=(n_rows, d))
        values /= math.sqrt(df / max(df - 2.0, 0.2))
        meta["marginal_df"] = df
    elif family == "skewed":
        skew = float(rng.uniform(0.3, 1.2))
        values = np.exp(skew * rng.normal(size=(n_rows, d)))
        values -= np.exp(0.5 * skew**2)
        meta["skew_strength"] = skew
    elif family == "multimodal":
        components = int(rng.integers(2, 6))
        labels = rng.integers(0, components, size=n_rows)
        centers = rng.normal(scale=rng.uniform(0.8, 2.5), size=(components, d))
        values = centers[labels] + rng.normal(
            scale=rng.uniform(0.2, 1.0), size=(n_rows, d)
        )
        meta["mixture_components"] = components
    elif family == "clustered":
        clusters = int(rng.integers(3, 12))
        probs = rng.dirichlet(np.full(clusters, rng.uniform(0.2, 1.5)))
        labels = rng.choice(clusters, size=n_rows, p=probs)
        centers = rng.normal(scale=rng.uniform(1.0, 3.0), size=(clusters, d))
        values = centers[labels] + rng.normal(
            scale=rng.uniform(0.05, 0.6), size=(n_rows, d)
        )
        meta["clusters"] = clusters
        meta["smallest_cluster_probability"] = float(probs.min())
    elif family == "near_collinear":
        rank = max(1, min(d, int(math.ceil(d * rng.uniform(0.05, 0.30)))))
        base = rng.normal(size=(n_rows, rank))
        selectors = rng.integers(0, rank, size=d)
        values = base[:, selectors] + rng.normal(
            scale=rng.uniform(1e-3, 0.08), size=(n_rows, d)
        )
        covariance_strength = 0.98
        meta["effective_rank"] = rank
    elif family == "mixed_local_global":
        rank = max(2, min(12, d // 3))
        latent = rng.normal(size=(n_rows, rank))
        values = latent @ rng.normal(scale=1.0 / math.sqrt(rank), size=(rank, d))
        values += rng.normal(scale=rng.uniform(0.1, 0.5), size=(n_rows, d))
        groups = max(1, min(8, d // 4))
        for group in range(groups):
            cols = np.arange(group, d, groups)
            values[:, cols] += rng.normal(size=(n_rows, 1))
        meta["local_groups"] = groups
    else:
        raise ValueError(f"Unknown geometry family: {family}")

    if extrapolation_level > 0:
        direction = rng.normal(size=d)
        direction /= max(float(np.linalg.norm(direction)), 1e-8)
        values[n_context:] += extrapolation_level * direction[None, :]
    values = _robust_standardize(values)
    _require_finite(values, "realx_geometry_nonfinite_x")
    return values, covariance_strength, meta


def _category_codes(
    rng: np.random.Generator,
    latent: np.ndarray,
    cardinality: int,
    *,
    rare: bool,
) -> np.ndarray:
    n = len(latent)
    if rare:
        probs = rng.dirichlet(
            np.concatenate(([0.08], np.ones(max(cardinality - 1, 1))))
        )
        codes = rng.choice(cardinality, size=n, p=probs)
    else:
        cuts = np.quantile(latent, np.linspace(0.0, 1.0, cardinality + 1)[1:-1])
        codes = np.digitize(latent, cuts)
    return np.asarray(codes, dtype=np.int64)


def _typed_features(
    rng: np.random.Generator,
    continuous: np.ndarray,
    *,
    feature_type: str,
    rare_categories: bool,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    n_rows, d = continuous.shape
    raw: dict[str, Any] = {}
    encoded: list[np.ndarray] = []
    type_counts = {
        "continuous_features": 0,
        "binary_features": 0,
        "categorical_features": 0,
        "onehot_features": 0,
        "ordinal_features": 0,
    }
    if feature_type == "mixed":
        choices = rng.choice(
            ("continuous", "binary", "sparse_binary", "categorical", "ordinal"),
            size=d,
            p=(0.42, 0.12, 0.12, 0.20, 0.14),
        )
    else:
        choices = np.asarray([feature_type] * d)

    onehot_cursor = 0
    group_id = 0
    while onehot_cursor < d:
        kind = str(choices[onehot_cursor])
        latent = continuous[:, onehot_cursor]
        if kind == "continuous":
            raw[f"x{onehot_cursor}"] = latent.astype(np.float32)
            encoded.append(latent[:, None])
            type_counts["continuous_features"] += 1
            onehot_cursor += 1
        elif kind in {"binary", "sparse_binary"}:
            if kind == "sparse_binary":
                probability = _sample_log_uniform(rng, 0.003, 0.20)
                values = (rng.random(n_rows) < probability).astype(np.float32)
            else:
                threshold = float(np.quantile(latent, rng.uniform(0.2, 0.8)))
                values = (latent > threshold).astype(np.float32)
            raw[f"x{onehot_cursor}"] = values
            encoded.append(values[:, None])
            type_counts["binary_features"] += 1
            onehot_cursor += 1
        elif kind in {"categorical", "ordinal"}:
            cardinality = int(rng.integers(2, 13 if kind == "categorical" else 9))
            codes = _category_codes(rng, latent, cardinality, rare=rare_categories)
            if kind == "categorical":
                labels = np.asarray([f"c{value}" for value in codes], dtype=object)
                raw[f"x{onehot_cursor}"] = pd.Categorical(labels)
                onehot = np.eye(cardinality, dtype=np.float64)[codes]
                encoded.append(onehot)
                type_counts["categorical_features"] += 1
            else:
                raw[f"x{onehot_cursor}"] = codes.astype(np.float32)
                encoded.append(
                    (codes / max(cardinality - 1, 1)).astype(np.float64)[:, None]
                )
                type_counts["ordinal_features"] += 1
            onehot_cursor += 1
        elif kind == "onehot":
            width = int(min(d - onehot_cursor, rng.integers(2, 9)))
            if width < 2:
                choices[onehot_cursor] = "binary"
                continue
            codes = _category_codes(
                rng,
                continuous[:, onehot_cursor],
                width,
                rare=rare_categories,
            )
            group = np.eye(width, dtype=np.float32)[codes]
            for offset in range(width):
                raw[f"oh{group_id}_{offset}"] = group[:, offset]
                encoded.append(group[:, offset : offset + 1])
                type_counts["onehot_features"] += 1
            group_id += 1
            onehot_cursor += width
        else:
            raise ValueError(f"Unknown feature type: {kind}")

    frame = pd.DataFrame(raw)
    encoded_array = np.column_stack(encoded).astype(np.float64)
    _require_finite(encoded_array, "realx_geometry_nonfinite_encoded_x")
    return frame, encoded_array, {**type_counts, "onehot_groups": group_id}


def _fan_in_indices(
    rng: np.random.Generator,
    d: int,
    mode: str,
    informative_fraction: float,
) -> np.ndarray:
    informative_cap = max(1, min(d, int(round(d * informative_fraction))))
    if mode == "low":
        size = int(rng.integers(1, min(informative_cap, 8) + 1))
    elif mode == "medium":
        lower = min(informative_cap, max(2, int(math.ceil(math.sqrt(d)))))
        upper = min(informative_cap, max(lower, int(math.ceil(0.5 * d))))
        size = int(rng.integers(lower, upper + 1))
    elif mode == "all":
        size = informative_cap
    elif mode == "local_global":
        size = informative_cap
    else:
        raise ValueError(f"Unknown fan-in mode: {mode}")
    return np.sort(rng.choice(d, size=size, replace=False))


def _mapping_values(
    rng: np.random.Generator,
    encoded_x: np.ndarray,
    *,
    family: str,
    complexity: float,
    fan_in_mode: str,
    informative_fraction: float,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    n_rows, d = encoded_x.shape
    active = _fan_in_indices(rng, d, fan_in_mode, informative_fraction)
    x = encoded_x[:, active]
    fan_in = x.shape[1]
    meta: dict[str, Any] = {"active_encoded_indices": active.tolist()}
    weight_scale = 1.0 / math.sqrt(max(fan_in, 1))

    if family in {"linear", "sparse_linear"}:
        if family == "sparse_linear":
            keep = max(1, int(round(fan_in * rng.uniform(0.05, 0.35))))
            active_local = np.sort(rng.choice(fan_in, size=keep, replace=False))
            x_local = x[:, active_local]
        else:
            keep = fan_in
            x_local = x
        out = x_local @ rng.normal(scale=1.0 / math.sqrt(max(keep, 1)), size=keep)
        meta["nonzero_coefficients"] = keep
    elif family in {"additive_nonlinear", "gam"}:
        terms = min(fan_in, max(1, int(round(2 + complexity * 18))))
        chosen = rng.choice(fan_in, size=terms, replace=False)
        out = np.zeros(n_rows, dtype=np.float64)
        kinds = ("sine", "tanh", "square", "absolute", "sigmoid")
        for index in chosen:
            column = x[:, int(index)]
            kind = str(rng.choice(kinds))
            if kind == "sine":
                term = np.sin(
                    rng.uniform(0.3, 3.0) * column + rng.uniform(-np.pi, np.pi)
                )
            elif kind == "tanh":
                term = np.tanh(rng.uniform(0.5, 2.5) * column)
            elif kind == "square":
                term = np.square(np.clip(column, -3.0, 3.0)) - 1.0
            elif kind == "absolute":
                term = np.abs(column) - np.mean(np.abs(column))
            else:
                term = 2.0 / (1.0 + np.exp(-np.clip(column, -10.0, 10.0))) - 1.0
            out += rng.normal() * term / math.sqrt(terms)
        if family == "gam":
            out = np.tanh(out) + 0.2 * out
        meta["additive_terms"] = terms
    elif family == "polynomial_interaction":
        out = x @ rng.normal(scale=weight_scale, size=fan_in)
        interactions = max(1, int(round(1 + 12 * complexity)))
        for _ in range(interactions):
            i, j = rng.integers(0, fan_in, size=2)
            out += (
                rng.normal(scale=1.0 / math.sqrt(interactions))
                * np.clip(x[:, i], -3.0, 3.0)
                * np.clip(x[:, j], -3.0, 3.0)
            )
        meta["interaction_terms"] = interactions
    elif family == "piecewise_smooth":
        projection = x @ rng.normal(scale=weight_scale, size=fan_in)
        knots = np.sort(rng.uniform(-2.0, 2.0, size=max(2, int(2 + 6 * complexity))))
        out = 0.3 * projection
        for knot in knots:
            out += rng.normal(scale=0.5) * np.maximum(projection - knot, 0.0)
        meta["knots"] = len(knots)
    elif family == "threshold":
        rules = max(1, int(round(1 + 10 * complexity)))
        out = np.zeros(n_rows, dtype=np.float64)
        for _ in range(rules):
            col = int(rng.integers(0, fan_in))
            threshold = float(np.quantile(x[:, col], rng.uniform(0.1, 0.9)))
            out += rng.normal(scale=1.0 / math.sqrt(rules)) * (x[:, col] > threshold)
        meta["threshold_rules"] = rules
    elif family == "forest":
        trees = max(3, int(round(4 + 20 * complexity)))
        depth = max(1, int(round(1 + 5 * complexity)))
        out = np.zeros(n_rows, dtype=np.float64)
        for _ in range(trees):
            tree = np.ones(n_rows, dtype=np.float64)
            for _ in range(depth):
                col = int(rng.integers(0, fan_in))
                threshold = float(np.quantile(x[:, col], rng.uniform(0.1, 0.9)))
                tree *= np.where(x[:, col] > threshold, 1.0, -1.0)
            out += rng.normal(scale=1.0 / math.sqrt(trees)) * tree
        meta.update({"trees": trees, "tree_depth": depth})
    elif family == "gp":
        rank = max(8, int(round(8 + 48 * complexity)))
        center_idx = rng.choice(n_rows, size=min(rank, n_rows), replace=False)
        centers = x[center_idx]
        length = math.sqrt(max(fan_in, 1)) * _sample_log_uniform(rng, 0.35, 2.5)
        sqdist = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        features = np.exp(-0.5 * sqdist / max(length**2, 1e-8))
        coefficients = rng.normal(
            scale=1.0 / math.sqrt(features.shape[1]), size=features.shape[1]
        )
        out = features @ coefficients
        meta.update({"kernel_rank": features.shape[1], "kernel_length": length})
    elif family == "rff":
        width = max(16, int(round(16 + 112 * complexity)))
        bandwidth = _sample_log_uniform(rng, 0.2, 3.5)
        omega = rng.normal(scale=bandwidth, size=(fan_in, width))
        phase = rng.uniform(0.0, 2.0 * np.pi, size=width)
        coefficients = rng.normal(scale=1.0 / math.sqrt(width), size=width)
        out = np.cos(x @ omega + phase) @ coefficients
        meta.update({"rff_width": width, "rff_bandwidth": bandwidth})
    elif family == "random_nn":
        width = max(8, int(round(8 + 56 * complexity)))
        depth = 1 + int(complexity > 0.65)
        hidden = np.tanh(
            x @ rng.normal(scale=weight_scale, size=(fan_in, width))
            + rng.normal(scale=0.3, size=width)
        )
        if depth == 2:
            hidden = np.tanh(
                hidden @ rng.normal(scale=1.0 / math.sqrt(width), size=(width, width))
            )
        out = hidden @ rng.normal(scale=1.0 / math.sqrt(width), size=width)
        meta.update({"nn_width": width, "nn_depth": depth})
    elif family == "monotone":
        weights = np.abs(rng.normal(scale=weight_scale, size=fan_in))
        out = np.log1p(np.exp(np.clip(x @ weights, -20.0, 20.0)))
    elif family == "periodic":
        components = max(1, int(round(1 + 8 * complexity)))
        out = np.zeros(n_rows, dtype=np.float64)
        for _ in range(components):
            projection = x @ rng.normal(scale=weight_scale, size=fan_in)
            out += np.sin(
                rng.uniform(0.2, 4.0) * projection + rng.uniform(-np.pi, np.pi)
            ) / math.sqrt(components)
        meta["periodic_components"] = components
    elif family == "localized_bumps":
        bumps = max(2, int(round(2 + 14 * complexity)))
        out = np.zeros(n_rows, dtype=np.float64)
        for _ in range(bumps):
            center = x[int(rng.integers(0, n_rows))]
            length = math.sqrt(max(fan_in, 1)) * _sample_log_uniform(rng, 0.2, 1.2)
            sqdist = ((x - center) ** 2).sum(axis=1)
            out += rng.normal(scale=1.0 / math.sqrt(bumps)) * np.exp(
                -0.5 * sqdist / max(length**2, 1e-8)
            )
        meta["bumps"] = bumps
    elif family == "latent_factor":
        factors = max(2, int(round(2 + 10 * complexity)))
        latent = x @ rng.normal(scale=weight_scale, size=(fan_in, factors))
        out = np.sum(np.tanh(latent), axis=1) / math.sqrt(factors)
        meta["target_latent_factors"] = factors
    elif family == "mixed_sparse_dense":
        dense = x @ rng.normal(scale=weight_scale, size=fan_in)
        sparse_count = max(1, min(fan_in, int(round(1 + 6 * complexity))))
        sparse_idx = rng.choice(fan_in, size=sparse_count, replace=False)
        sparse = np.zeros(n_rows, dtype=np.float64)
        for index in sparse_idx:
            sparse += rng.normal() * np.sin(x[:, int(index)] * rng.uniform(0.5, 3.0))
        out = 0.55 * dense + 0.45 * sparse / math.sqrt(sparse_count)
        meta["sparse_strong_terms"] = sparse_count
    else:
        raise ValueError(f"Unknown mapping family: {family}")

    out = _soft_clip(np.asarray(out, dtype=np.float64), 12.0)
    _require_finite(out, "realx_geometry_nonfinite_target")
    if float(np.std(out)) < 1e-6:
        raise ValueError("realx_geometry_constant_target")
    return out, fan_in, meta


def _apply_target_transform(
    rng: np.random.Generator,
    values: np.ndarray,
    transform: str,
) -> tuple[np.ndarray, float, float]:
    amplitude = _sample_log_uniform(rng, 0.25, 4.0)
    offset = float(rng.normal(scale=1.5))
    base = np.asarray(values, dtype=np.float64)
    if transform == "regular":
        transformed = base
    elif transform == "bounded":
        transformed = np.tanh(base)
    elif transform == "quantized":
        levels = int(rng.integers(3, 17))
        clipped = np.tanh(base)
        transformed = np.round((clipped + 1.0) * (levels - 1) / 2.0)
        transformed = transformed * 2.0 / max(levels - 1, 1) - 1.0
    elif transform == "heavy_tailed":
        power = float(rng.uniform(1.2, 2.2))
        transformed = np.sign(base) * np.power(np.abs(base) + 1e-4, power)
    elif transform == "near_constant":
        amplitude *= _sample_log_uniform(rng, 1e-3, 5e-2)
        transformed = base
    else:
        raise ValueError(f"Unknown target transform: {transform}")
    result = _soft_clip(offset + amplitude * transformed, 30.0)
    _require_finite(result, "realx_geometry_nonfinite_target")
    return result, amplitude, offset


def _sample_noise(
    rng: np.random.Generator,
    x_context: np.ndarray,
    f_context: np.ndarray,
    family: str,
    *,
    forced_strength: float | None,
    label_contamination_rate: float,
) -> tuple[np.ndarray, float]:
    n = len(f_context)
    signal_scale = max(float(np.std(f_context)), 0.05)
    if forced_strength is not None:
        ratio = float(forced_strength)
    elif family == "near_zero":
        ratio = _sample_log_uniform(rng, 1e-3, 0.03)
    elif family == "high_noise":
        ratio = _sample_log_uniform(rng, 0.6, 2.0)
    else:
        ratio = _sample_log_uniform(rng, 0.03, 0.55)
    scale = max(signal_scale * ratio, 1e-6)
    if family in {"gaussian", "near_zero", "high_noise"}:
        standardized = rng.normal(size=n)
    elif family == "heteroscedastic":
        projection = x_context @ rng.normal(
            scale=1.0 / math.sqrt(max(x_context.shape[1], 1)),
            size=x_context.shape[1],
        )
        local = 0.2 + 1.8 / (1.0 + np.exp(-np.clip(projection, -10.0, 10.0)))
        standardized = rng.normal(size=n) * local
    elif family == "student_t":
        df = float(rng.uniform(2.2, 7.0))
        standardized = rng.standard_t(df, size=n)
        standardized /= math.sqrt(df / max(df - 2.0, 0.2))
    elif family == "skewed":
        skew = float(rng.uniform(0.3, 1.0))
        standardized = np.exp(skew * rng.normal(size=n))
        standardized -= np.exp(0.5 * skew**2)
        standardized /= max(float(np.std(standardized)), 1e-6)
    elif family == "mixture":
        rare = rng.random(n) < rng.uniform(0.02, 0.20)
        standardized = rng.normal(size=n)
        standardized[rare] += rng.normal(
            scale=rng.uniform(3.0, 10.0), size=int(rare.sum())
        )
    elif family == "local_variance":
        center = x_context[int(rng.integers(0, n))]
        distance = np.sqrt(np.mean((x_context - center) ** 2, axis=1))
        local = 0.15 + 2.0 * distance / max(float(np.median(distance)), 1e-6)
        standardized = rng.normal(size=n) * np.clip(local, 0.1, 5.0)
    elif family == "label_contamination":
        standardized = rng.normal(size=n)
        mask = rng.random(n) < max(label_contamination_rate, 0.02)
        standardized[mask] += rng.normal(
            scale=rng.uniform(5.0, 15.0), size=int(mask.sum())
        )
    elif family == "regime_dependent":
        projection = x_context[:, 0]
        standardized = rng.normal(size=n)
        standardized += (projection > np.quantile(projection, 0.8)) * rng.normal(
            loc=1.5, scale=2.5, size=n
        )
    else:
        raise ValueError(f"Unknown noise family: {family}")
    noise = _soft_clip(scale * standardized, 50.0).astype(np.float32)
    _require_finite(noise, "realx_geometry_nonfinite_noise")
    return noise, scale


def _inject_feature_corruption(
    rng: np.random.Generator,
    frame: pd.DataFrame,
    *,
    n_context: int,
    missingness_mechanism: str,
    missing_fraction: float,
    missing_indicators: bool,
) -> pd.DataFrame:
    result = frame.copy()
    if missing_fraction <= 0 or missingness_mechanism == "none":
        return result
    original_columns = list(result.columns)
    n_rows, n_cols = result.shape
    if missingness_mechanism == "mcar":
        mask = rng.random((n_rows, n_cols)) < missing_fraction
    elif missingness_mechanism == "feature_dependent":
        driver = np.asarray(pd.factorize(result.iloc[:, 0], sort=True)[0], dtype=float)
        driver = (driver - np.mean(driver)) / max(float(np.std(driver)), 1e-6)
        probabilities = missing_fraction * (
            0.25 + 1.5 / (1.0 + np.exp(-np.clip(driver, -10.0, 10.0)))
        )
        mask = rng.random((n_rows, n_cols)) < probabilities[:, None]
    else:
        raise ValueError(f"Unknown missingness mechanism: {missingness_mechanism}")
    indicator_columns: dict[str, np.ndarray] = {}
    for column_index, column in enumerate(original_columns):
        selected = mask[:, column_index]
        if selected.all():
            selected[int(rng.integers(0, n_context))] = False
        result.loc[selected, column] = np.nan
        if missing_indicators and selected.any():
            indicator_columns[f"{column}__missing"] = selected.astype(np.float32)
    if indicator_columns:
        result = pd.concat(
            [result, pd.DataFrame(indicator_columns, index=result.index)],
            axis=1,
        )
    return result


class RealXGeometryPrior:
    """Deterministic stream of general synthetic tabular tasks."""

    def __init__(
        self,
        *,
        base_seed: int,
        split: Split = "train",
        config_path: str | Path | None = None,
        context_min: int | None = None,
        context_max: int | None = None,
        query_choices: tuple[int, ...] | None = None,
        query_pool_size: int | None = None,
        feature_min: int | None = None,
        feature_max: int | None = None,
        cell_budget: int | None = None,
        forced_geometry: str | None = None,
        forced_feature_type: str | None = None,
        forced_mapping: str | None = None,
        forced_noise: str | None = None,
        forced_fan_in_mode: str | None = None,
        forced_n_context: int | None = None,
        forced_n_query: int | None = None,
        forced_n_features: int | None = None,
        forced_noise_strength: float | None = None,
        forced_informative_fraction: float | None = None,
        forced_complexity: float | None = None,
        forced_target_transform: str | None = None,
        clean_corruptions: bool = False,
    ) -> None:
        if config_path is None:
            config_path = (
                Path(__file__).resolve().parents[3]
                / "configs"
                / "priors"
                / "realx_geometry_prior.json"
            )
        self.config_path = Path(config_path)
        self.settings = json.loads(self.config_path.read_text(encoding="utf-8"))
        if not bool(self.settings.get("synthetic_only")):
            raise ValueError(
                "realx_geometry prior config must declare synthetic_only=true."
            )
        self.base_seed = int(base_seed)
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown split: {split}")
        self.split = split
        self.context_min = int(context_min or self.settings["context_range"][0])
        self.context_max = int(context_max or self.settings["context_range"][1])
        self.query_choices = tuple(
            int(value) for value in (query_choices or self.settings["query_choices"])
        )
        self.query_pool_size = None if query_pool_size is None else int(query_pool_size)
        if self.query_pool_size is not None and self.query_pool_size < 1:
            raise ValueError("query_pool_size must be positive.")
        self.feature_min = int(feature_min or self.settings["feature_range"][0])
        self.feature_max = int(feature_max or self.settings["feature_range"][1])
        self.cell_budget = int(cell_budget or self.settings["cell_budget"])
        self.forced_geometry = forced_geometry
        self.forced_feature_type = forced_feature_type
        self.forced_mapping = forced_mapping
        self.forced_noise = forced_noise
        self.forced_fan_in_mode = forced_fan_in_mode
        self.forced_n_context = forced_n_context
        self.forced_n_query = forced_n_query
        self.forced_n_features = forced_n_features
        self.forced_noise_strength = forced_noise_strength
        self.forced_informative_fraction = forced_informative_fraction
        self.forced_complexity = forced_complexity
        self.forced_target_transform = forced_target_transform
        self.clean_corruptions = bool(clean_corruptions)

    def _choice(
        self,
        rng: np.random.Generator,
        items: tuple[str, ...],
        weight_key: str | None,
    ) -> str:
        if weight_key is None:
            return str(rng.choice(items))
        weights = _normalise_weights(items, self.settings[weight_key])
        return str(rng.choice(items, p=weights))

    def _sample_spec(self, seed: int) -> dict[str, Any]:
        rng = _rng(seed, 1)
        if (
            self.forced_n_context is not None
            and self.forced_n_query is not None
            and self.forced_n_features is not None
        ):
            n_context = int(self.forced_n_context)
            n_query = int(self.forced_n_query)
            n_features = int(self.forced_n_features)
        else:
            n_context, n_query, n_features = _sample_shape(
                rng,
                split=self.split,
                context_min=self.context_min,
                context_max=self.context_max,
                query_choices=self.query_choices,
                feature_min=self.feature_min,
                feature_max=self.feature_max,
                cell_budget=self.cell_budget,
            )
        if (n_context + n_query) * n_features > self.cell_budget:
            raise ValueError("realx_geometry_cell_budget_exceeded")

        geometry = self.forced_geometry or self._choice(
            rng, TRAIN_GEOMETRIES, "train_geometry_weights"
        )
        mapping = self.forced_mapping or self._choice(
            rng, TRAIN_MAPPINGS, "train_mapping_weights"
        )
        feature_type = self.forced_feature_type or self._choice(
            rng, FEATURE_TYPES, "train_feature_type_weights"
        )
        noise = self.forced_noise or self._choice(
            rng, NOISE_FAMILIES, "train_noise_weights"
        )
        fan_in_mode = self.forced_fan_in_mode or str(
            rng.choice(FAN_IN_MODES, p=(0.22, 0.28, 0.32, 0.18))
        )
        complexity = float(rng.beta(2.0, 2.0))
        if self.forced_complexity is not None:
            complexity = float(self.forced_complexity)
            if not 0.0 <= complexity <= 1.0:
                raise ValueError("forced_complexity must be in [0, 1].")
        informative_fraction = float(np.clip(rng.beta(2.0, 1.5), 0.05, 1.0))
        if fan_in_mode == "all":
            informative_fraction = (
                1.0
                if bool(self.settings.get("true_all_feature_mode", False))
                else float(rng.uniform(0.75, 1.0))
            )
        if self.forced_informative_fraction is not None:
            informative_fraction = float(self.forced_informative_fraction)
        target_transform = self.forced_target_transform or str(
            rng.choice(TARGET_TRANSFORMS, p=(0.76, 0.08, 0.06, 0.06, 0.04))
        )
        missingness = (
            str(rng.choice(("mcar", "feature_dependent")))
            if rng.random()
            < float(self.settings["rare_mechanism_probabilities"]["missingness"])
            else "none"
        )
        missing_fraction = (
            float(rng.uniform(0.01, 0.25)) if missingness != "none" else 0.0
        )
        outlier_rate = (
            float(rng.uniform(0.001, 0.08))
            if rng.random()
            < float(self.settings["rare_mechanism_probabilities"]["outliers"])
            else 0.0
        )
        near_duplicate_rate = (
            float(rng.uniform(0.005, 0.08))
            if rng.random()
            < float(
                self.settings["rare_mechanism_probabilities"]["near_duplicate_rows"]
            )
            else 0.0
        )
        rare_subpopulation = (
            float(rng.uniform(0.005, 0.08))
            if rng.random()
            < float(self.settings["rare_mechanism_probabilities"]["rare_subpopulation"])
            else 0.0
        )
        extrapolation = (
            float(rng.uniform(0.3, 2.5))
            if rng.random()
            < float(self.settings["rare_mechanism_probabilities"]["extrapolation"])
            else 0.0
        )
        label_contamination_rate = (
            float(rng.uniform(0.005, 0.08)) if noise == "label_contamination" else 0.0
        )
        rare_categories = bool(
            feature_type in {"categorical", "mixed"} and rng.random() < 0.25
        )
        if self.clean_corruptions:
            missingness = "none"
            missing_fraction = 0.0
            outlier_rate = 0.0
            near_duplicate_rate = 0.0
            rare_subpopulation = 0.0
            extrapolation = 0.0
            label_contamination_rate = 0.0
            rare_categories = False

        spec = {
            "n_context": n_context,
            "n_query": n_query,
            "n_features": n_features,
            "geometry": geometry,
            "feature_type": feature_type,
            "mapping": mapping,
            "noise": noise,
            "fan_in_mode": fan_in_mode,
            "complexity": complexity,
            "informative_fraction": informative_fraction,
            "target_transform": target_transform,
            "missingness": missingness,
            "missing_fraction": missing_fraction,
            "missing_indicators": bool(
                not self.clean_corruptions
                and missingness != "none"
                and rng.random() < 0.35
            ),
            "outlier_rate": outlier_rate,
            "near_duplicate_rate": near_duplicate_rate,
            "rare_subpopulation": rare_subpopulation,
            "extrapolation": extrapolation,
            "label_contamination_rate": label_contamination_rate,
            "rare_categories": rare_categories,
        }
        return spec


    def _sample_once(self, step: int, attempt: int) -> GeneratedRealXGeometryEpisode:
        seed = self.base_seed + 1_000_003 * int(step) + 100_000_007 * int(attempt)
        spec = self._sample_spec(seed)
        x_rng = _rng(seed, 2)
        mapping_rng = _rng(seed, 3)
        target_rng = _rng(seed, 4)
        noise_rng = _rng(seed, 5)
        corruption_rng = _rng(seed, 6)
        n_context = int(spec["n_context"])
        nominal_n_query = int(spec["n_query"])
        n_query = (
            nominal_n_query if self.query_pool_size is None else self.query_pool_size
        )
        d = int(spec["n_features"])

        continuous, covariance_strength, geometry_meta = _continuous_geometry(
            x_rng,
            n_context=n_context,
            n_query=n_query,
            d=d,
            family=str(spec["geometry"]),
            extrapolation_level=float(spec["extrapolation"]),
        )
        if float(spec["outlier_rate"]) > 0:
            mask = x_rng.random(continuous.shape) < float(spec["outlier_rate"])
            continuous[mask] += x_rng.standard_t(3.0, size=int(mask.sum())) * 8.0
            continuous = _soft_clip(continuous, 30.0)
        if float(spec["rare_subpopulation"]) > 0:
            count = max(
                1, int(round(len(continuous) * float(spec["rare_subpopulation"])))
            )
            indices = x_rng.choice(len(continuous), size=count, replace=False)
            continuous[indices] += x_rng.normal(loc=3.0, scale=0.5, size=(count, d))
        if float(spec["near_duplicate_rate"]) > 0:
            count = max(
                1, int(round(len(continuous) * float(spec["near_duplicate_rate"])))
            )
            destinations = x_rng.choice(len(continuous), size=count, replace=False)
            sources = x_rng.integers(0, len(continuous), size=count)
            continuous[destinations] = continuous[sources] + x_rng.normal(
                scale=1e-3, size=(count, d)
            )

        frame, encoded_x, type_meta = _typed_features(
            x_rng,
            continuous,
            feature_type=str(spec["feature_type"]),
            rare_categories=bool(spec["rare_categories"]),
        )
        base_target, fan_in, mapping_meta = _mapping_values(
            mapping_rng,
            encoded_x,
            family=str(spec["mapping"]),
            complexity=float(spec["complexity"]),
            fan_in_mode=str(spec["fan_in_mode"]),
            informative_fraction=float(spec["informative_fraction"]),
        )
        f_all, amplitude, offset = _apply_target_transform(
            target_rng, base_target, str(spec["target_transform"])
        )
        f_context = f_all[:n_context].astype(np.float32)
        f_query = f_all[n_context:].astype(np.float32)
        noise, noise_scale = _sample_noise(
            noise_rng,
            encoded_x[:n_context],
            f_context,
            str(spec["noise"]),
            forced_strength=self.forced_noise_strength,
            label_contamination_rate=float(spec["label_contamination_rate"]),
        )
        y_context = (f_context + noise).astype(np.float32)
        corrupted = _inject_feature_corruption(
            corruption_rng,
            frame,
            n_context=n_context,
            missingness_mechanism=str(spec["missingness"]),
            missing_fraction=float(spec["missing_fraction"]),
            missing_indicators=bool(spec["missing_indicators"]),
        )
        budget_query_size = n_query if self.query_pool_size is None else nominal_n_query
        if corrupted.shape[1] * (n_context + budget_query_size) > self.cell_budget:
            raise ValueError("realx_geometry_cell_budget_exceeded")
        if all(
            int(pd.Series(corrupted.iloc[:n_context, index]).nunique(dropna=False)) <= 1
            for index in range(corrupted.shape[1])
        ):
            raise ValueError("realx_geometry_constant_context")
        _require_finite(f_context, "realx_geometry_nonfinite_target")
        _require_finite(f_query, "realx_geometry_nonfinite_target")
        _require_finite(y_context, "realx_geometry_nonfinite_y")

        config = RealXGeometryTaskConfig(
            generator_version="realx_geometry",
            prior_config_version=str(self.settings["config_version"]),
            split=str(self.split),
            n_context=n_context,
            n_query=n_query,
            n_features=int(corrupted.shape[1]),
            encoded_features=int(encoded_x.shape[1]),
            cells=int(corrupted.shape[1] * (n_context + n_query)),
            geometry_family=str(spec["geometry"]),
            feature_type=str(spec["feature_type"]),
            mapping_family=str(spec["mapping"]),
            mapping_complexity=float(spec["complexity"]),
            fan_in_mode=str(spec["fan_in_mode"]),
            fan_in=int(fan_in),
            informative_fraction=float(spec["informative_fraction"]),
            nuisance_fraction=float(1.0 - spec["informative_fraction"]),
            covariance_strength=float(covariance_strength),
            noise_family=str(spec["noise"]),
            noise_strength=float(noise_scale),
            missingness_mechanism=str(spec["missingness"]),
            missing_fraction=float(spec["missing_fraction"]),
            missing_indicators=bool(spec["missing_indicators"]),
            outlier_rate=float(spec["outlier_rate"]),
            label_contamination_rate=float(spec["label_contamination_rate"]),
            near_duplicate_rate=float(spec["near_duplicate_rate"]),
            rare_subpopulation_fraction=float(spec["rare_subpopulation"]),
            extrapolation_level=float(spec["extrapolation"]),
            target_transform=str(spec["target_transform"]),
            target_amplitude=float(amplitude),
            target_offset=float(offset),
            target_context_std=float(np.std(f_context)),
            target_query_std=float(np.std(f_query)),
            context_y_std=float(np.std(y_context)),
            d_over_n=float(corrupted.shape[1] / max(n_context, 1)),
            resample_attempts=int(attempt),
        )
        return GeneratedRealXGeometryEpisode(
            batch=EpiRegressorBatch(
                X_context_raw=corrupted.iloc[:n_context].reset_index(drop=True),
                y_context_noisy_raw=y_context,
                X_query_raw=corrupted.iloc[n_context:].reset_index(drop=True),
                f_query_oracle_raw=f_query,
            ),
            config=config,
            seed=seed,
        )

    def sample_spec(self, step: int, attempt: int = 0) -> dict[str, Any]:
        """Return the deterministic task specification without materializing arrays."""
        seed = self.base_seed + 1_000_003 * int(step) + 100_000_007 * int(attempt)
        return {"seed": seed, **self._sample_spec(seed)}

    def sample(self, step: int) -> GeneratedRealXGeometryEpisode:
        errors: dict[str, int] = {}
        for attempt in range(64):
            try:
                return self._sample_once(step, attempt)
            except ValueError as error:
                reason = str(error)
                if reason.startswith("realx_geometry_"):
                    errors[reason] = errors.get(reason, 0) + 1
                    continue
                raise
        raise RuntimeError(
            "Synthetic realx-geometry prior failed after 64 deterministic "
            f"attempts: {errors}"
        )
