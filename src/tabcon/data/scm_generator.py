"""SCM generator: broad latent-SCM regression episodes with an explicit oracle.

The generator never standardizes the sampled latent function using episode
statistics and never empirically centres observation noise.  All scale control
comes from sampled generative parameters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from tabcon.models.epihead import EpiRegressorBatch

from tabcon.data.cc18_x import CC18Entry, CC18Split, CC18XPool

TargetRegime = Literal[
    "regular", "bounded", "discontinuous", "quantized", "near_constant", "heavy_tailed"
]
NoiseRegime = Literal[
    "gaussian",
    "near_zero",
    "high_noise",
    "student_t",
    "skewed",
    "asymmetric_contamination",
    "heteroscedastic",
]
EpisodeSource = Literal["synthetic", "real_x"]

TARGET_REGIMES: tuple[TargetRegime, ...] = (
    "regular",
    "bounded",
    "discontinuous",
    "quantized",
    "near_constant",
    "heavy_tailed",
)
TARGET_WEIGHTS = np.asarray([0.50, 0.10, 0.10, 0.10, 0.10, 0.10])
NOISE_REGIMES: tuple[NoiseRegime, ...] = (
    "gaussian",
    "near_zero",
    "high_noise",
    "student_t",
    "skewed",
    "asymmetric_contamination",
    "heteroscedastic",
)
NOISE_WEIGHTS = np.asarray([0.25, 0.15, 0.15, 0.15, 0.10, 0.10, 0.10])


@dataclass(frozen=True)
class SCMEpisodeConfig:
    generator_version: str
    source: EpisodeSource
    source_task_id: int | None
    source_dataset: str | None
    n_context: int
    n_query: int
    n_features: int
    cells: int
    target_regime: TargetRegime
    noise_regime: NoiseRegime
    latent_amplitude: float
    latent_offset: float
    noise_scale: float
    noise_sample_mean: float
    noise_sample_std: float
    noise_max_abs: float
    latent_context_std: float
    latent_query_std: float
    target_levels: int | None
    mapping_counts: dict[str, int]
    correlated_roots: bool
    sparse_interaction_nodes: int
    irrelevant_features: int
    duplicate_features: int
    categorical_features: int
    missing_fraction: float
    missing_mechanism: str | None
    query_shift: float
    resample_attempts: int
    rejected_all_constant_context: int
    rejected_nonfinite: int


@dataclass(frozen=True)
class SCMEpisode:
    batch: EpiRegressorBatch
    config: SCMEpisodeConfig
    seed: int

    def metadata(self) -> dict[str, object]:
        return {"seed": self.seed, **asdict(self.config)}


def _rng(seed: int, stream: int) -> np.random.Generator:
    sequence = np.random.SeedSequence([int(seed), int(stream)])
    return np.random.default_rng(sequence)


def _soft_clip(values: np.ndarray, limit: float = 8.0) -> np.ndarray:
    return limit * np.tanh(np.asarray(values, dtype=np.float64) / limit)


def _require_finite(values: np.ndarray, reason: str) -> None:
    if not np.isfinite(np.asarray(values, dtype=np.float64)).all():
        raise ValueError(reason)


def _series_is_nonconstant(series: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return False
        if finite.size >= 2 and float(np.max(finite) - np.min(finite)) > 1e-10:
            return True
        return bool(finite.size != len(values) and len(values) > 1)
    return bool(int(series.astype("object").nunique(dropna=False)) > 1)


def _root_values(rng: np.random.Generator, n_rows: int, kind: str) -> np.ndarray:
    if kind == "normal":
        values = rng.normal(size=n_rows)
    elif kind == "uniform":
        values = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=n_rows)
    elif kind == "mixture":
        component = rng.random(n_rows) < rng.uniform(0.2, 0.8)
        separation = rng.uniform(1.0, 3.0)
        values = rng.normal(size=n_rows) + np.where(component, separation, -separation)
        values /= np.sqrt(1.0 + separation**2)
    elif kind == "student_t":
        degrees = float(rng.integers(3, 9))
        values = rng.standard_t(degrees, size=n_rows) / np.sqrt(degrees / (degrees - 2))
    elif kind == "categorical":
        levels = int(rng.integers(2, 13))
        probs = rng.dirichlet(np.ones(levels))
        codes = rng.choice(levels, size=n_rows, p=probs)
        embeddings = rng.normal(size=levels)
        values = embeddings[codes]
    else:
        raise ValueError(kind)
    values = _soft_clip(values)
    _require_finite(values, "nonfinite_scm_node")
    return values


def _mapped_node(
    rng: np.random.Generator,
    parents: np.ndarray,
    mapping: str,
) -> np.ndarray:
    parents = np.asarray(parents, dtype=np.float64)
    _require_finite(parents, "nonfinite_scm_node")
    fan_in = max(parents.shape[1], 1)
    weights = rng.normal(scale=1 / np.sqrt(fan_in), size=parents.shape[1])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        pre = _soft_clip(parents @ weights + rng.normal(scale=0.3), 6.0)
        if mapping == "linear":
            out = pre
        elif mapping == "tanh":
            out = np.tanh(pre)
        elif mapping == "relu":
            out = np.maximum(pre, 0.0) - 0.4
        elif mapping == "sigmoid":
            out = 2.0 / (1.0 + np.exp(-pre)) - 1.0
        elif mapping == "sine":
            out = np.sin(rng.uniform(0.5, 3.0) * pre + rng.uniform(-np.pi, np.pi))
        elif mapping == "absolute":
            out = np.abs(pre) - 0.8
        elif mapping == "square":
            out = np.square(np.clip(pre, -3.0, 3.0)) / 3.0 - 0.6
        elif mapping == "signed_power":
            power = rng.uniform(0.4, 2.5)
            out = np.sign(pre) * np.power(np.abs(pre) + 1e-4, power)
        elif mapping == "step":
            out = (pre > rng.uniform(-1.0, 1.0)).astype(float) * 2.0 - 1.0
        elif mapping == "modulo":
            period = rng.uniform(0.5, 3.0)
            out = np.mod(pre + period / 2, period) / period * 2.0 - 1.0
        elif mapping == "rff":
            width = int(rng.integers(8, 33))
            omega = rng.normal(scale=rng.uniform(0.3, 2.0), size=(fan_in, width))
            phase = rng.uniform(0, 2 * np.pi, size=width)
            coeff = rng.normal(scale=1 / np.sqrt(width), size=width)
            out = np.cos(parents @ omega + phase) @ coeff
        elif mapping == "gp":
            # A low-rank RBF GP draw: scalable and distinct from stationary RFF.
            rank = int(rng.integers(8, 25))
            centres = rng.normal(size=(rank, fan_in))
            length = rng.uniform(0.4, 2.5)
            sqdist = ((parents[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
            features = np.exp(-0.5 * sqdist / length**2)
            out = features @ rng.normal(scale=1 / np.sqrt(rank), size=rank)
        elif mapping in {"tree", "forest"}:
            trees = 1 if mapping == "tree" else int(rng.integers(3, 9))
            out = np.zeros(len(pre), dtype=np.float64)
            for _ in range(trees):
                depth = int(rng.integers(1, 5))
                tree_value = np.zeros(len(pre), dtype=np.float64)
                for _ in range(depth):
                    feature = int(rng.integers(0, fan_in))
                    threshold = rng.uniform(-1.5, 1.5)
                    tree_value += rng.normal() * (parents[:, feature] > threshold)
                out += tree_value / np.sqrt(trees * depth)
        else:
            raise ValueError(mapping)
        out = _soft_clip(out, 8.0)
    _require_finite(out, "nonfinite_scm_node")
    return out


def _latent_scm(
    rng: np.random.Generator,
    *,
    n_rows: int,
    n_observed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int], bool, int]:
    hidden = max(4, min(64, int(np.ceil(0.35 * n_observed))))
    n_nodes = n_observed + hidden + 1
    n_roots = max(2, min(n_nodes - 1, int(np.ceil(rng.uniform(0.2, 0.5) * n_nodes))))
    nodes: list[np.ndarray] = []
    mappings: list[str] = []
    root_kinds = ("normal", "uniform", "mixture", "student_t", "categorical")
    for _ in range(n_roots):
        kind = str(rng.choice(root_kinds))
        nodes.append(_root_values(rng, n_rows, kind))
        mappings.append(f"root_{kind}")
    correlated_roots = bool(n_roots >= 2 and rng.random() < 0.35)
    if correlated_roots:
        shared = _root_values(rng, n_rows, "normal")
        selected = rng.choice(
            n_roots,
            size=int(rng.integers(2, n_roots + 1)),
            replace=False,
        )
        correlation = float(rng.uniform(0.2, 0.85))
        for index in selected:
            nodes[int(index)] = _soft_clip(
                correlation * shared + np.sqrt(1.0 - correlation**2) * nodes[int(index)]
            )
            _require_finite(nodes[int(index)], "nonfinite_scm_node")
    mapping_kinds = (
        "linear",
        "tanh",
        "relu",
        "sigmoid",
        "sine",
        "absolute",
        "square",
        "signed_power",
        "step",
        "modulo",
        "rff",
        "gp",
        "tree",
        "forest",
    )
    mapping_probs = np.asarray(
        [
            0.13,
            0.10,
            0.08,
            0.06,
            0.07,
            0.05,
            0.05,
            0.05,
            0.07,
            0.04,
            0.08,
            0.06,
            0.08,
            0.08,
        ]
    )
    sparse_interaction_nodes = 0
    for child in range(n_roots, n_nodes):
        n_parents = min(child, int(rng.integers(1, 5)))
        sparse_interaction_nodes += int(n_parents >= 2)
        parent_idx = rng.choice(child, size=n_parents, replace=False)
        kind = str(rng.choice(mapping_kinds, p=mapping_probs))
        parent_values = np.column_stack([nodes[int(i)] for i in parent_idx])
        nodes.append(_mapped_node(rng, parent_values, kind))
        mappings.append(kind)
    target_index = int(rng.integers(n_roots, n_nodes))
    candidates = np.asarray([i for i in range(n_nodes) if i != target_index])
    observed_idx = rng.choice(candidates, size=n_observed, replace=False)
    observed = np.column_stack([nodes[int(i)] for i in observed_idx])
    target = nodes[target_index].copy()
    _require_finite(observed, "nonfinite_scm_node")
    _require_finite(target, "nonfinite_scm_node")
    counts = {name: mappings.count(name) for name in sorted(set(mappings))}
    return observed, target, counts, correlated_roots, sparse_interaction_nodes


def _numeric_view(frame: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    columns: list[np.ndarray] = []
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            fill = float(np.median(finite)) if finite.size else 0.0
            values = np.where(np.isfinite(values), values, fill)
            scale = (
                float(np.subtract(*np.percentile(finite, [75, 25])))
                if finite.size
                else 1.0
            )
            scale = max(scale, float(np.std(finite)) if finite.size else 1.0, 1e-6)
            columns.append(_soft_clip((values - fill) / scale, 6.0))
        else:
            strings = series.astype("string").fillna("__MISSING__")
            categories = sorted(map(str, strings.unique()))
            embeddings = {value: float(rng.normal()) for value in categories}
            columns.append(np.asarray([embeddings[str(value)] for value in strings]))
    return np.column_stack(columns) if columns else np.empty((len(frame), 0))


def _augment_observed_features(
    rng: np.random.Generator,
    raw: pd.DataFrame,
    numeric: np.ndarray,
    *,
    n_context: int,
    requested_features: int,
    feature_mode: str | None = None,
) -> tuple[pd.DataFrame, np.ndarray, int, int, int, float, str | None]:
    raw = raw.copy().reset_index(drop=True)
    numeric = np.asarray(numeric, dtype=np.float64).copy()
    _require_finite(numeric, "nonfinite_episode")
    if raw.shape[1] < requested_features:
        missing = requested_features - raw.shape[1]
        values = rng.normal(size=(len(raw), missing))
        pad_columns = [
            f"irrelevant_pad_{raw.shape[1] + index}" for index in range(missing)
        ]
        raw = pd.concat(
            [raw, pd.DataFrame(values, columns=pad_columns, index=raw.index)],
            axis=1,
        )
        numeric = np.column_stack([numeric, values])
    if raw.shape[1] > requested_features:
        keep = np.sort(rng.choice(raw.shape[1], size=requested_features, replace=False))
        raw = raw.iloc[:, keep].copy()
        numeric = numeric[:, keep]

    irrelevant = 0
    if feature_mode is None and requested_features > 1 and rng.random() < 0.25:
        irrelevant = int(rng.integers(1, max(2, requested_features // 3 + 1)))
        indices = rng.choice(
            requested_features, size=min(irrelevant, requested_features), replace=False
        )
        for index in indices:
            values = rng.normal(size=len(raw))
            column = raw.columns[int(index)]
            raw[column] = values
            numeric[:, int(index)] = values
        irrelevant = len(indices)

    duplicates = 0
    if feature_mode is None and requested_features > 2 and rng.random() < 0.15:
        duplicates = int(rng.integers(1, max(2, requested_features // 10 + 1)))
        destinations = rng.choice(
            requested_features,
            size=min(duplicates, requested_features - 1),
            replace=False,
        )
        for destination in destinations:
            source = int(rng.integers(0, requested_features))
            if source == destination:
                source = (source + 1) % requested_features
            column = raw.columns[int(destination)]
            raw[column] = raw.iloc[:, source].to_numpy()
            numeric[:, int(destination)] = numeric[:, source]
        duplicates = len(destinations)

    categorical = 0
    categorical_trigger = feature_mode == "categorical_missing" or (
        feature_mode is None and requested_features and rng.random() < 0.20
    )
    if requested_features and categorical_trigger:
        categorical = int(rng.integers(1, max(2, requested_features // 2 + 1)))
        indices = rng.choice(
            requested_features, size=min(categorical, requested_features), replace=False
        )
        converted_indices: list[int] = []
        for index in indices:
            column_index = int(index)
            column = raw.columns[column_index]
            original_column = raw[column].copy()
            levels = int(rng.integers(2, 13))
            thresholds = np.linspace(-1.5, 1.5, levels - 1)
            codes = np.digitize(numeric[:, column_index], thresholds)
            converted = pd.Series(
                pd.Categorical([f"c{value}" for value in codes]),
                index=raw.index,
                name=column,
            )
            if _series_is_nonconstant(converted.iloc[:n_context]):
                raw[column] = converted
                converted_indices.append(column_index)
            else:
                # Avoid turning a valid univariate or low-dimensional numeric
                # task into a TabPFN-invalid all-constant categorical column.
                raw[column] = original_column
        categorical = len(converted_indices)

    missing_fraction = 0.0
    missing_mechanism: str | None = None
    missing_trigger = feature_mode == "categorical_missing" or (
        feature_mode is None and requested_features and rng.random() < 0.20
    )
    if requested_features and missing_trigger:
        missing_fraction = float(
            rng.uniform(0.10, 0.30)
            if feature_mode == "categorical_missing"
            else rng.uniform(0.01, 0.30)
        )
        missing_mechanism = str(rng.choice(("mcar", "mar")))
        if missing_mechanism == "mcar":
            mask = rng.random(raw.shape) < missing_fraction
        else:
            driver = numeric[:, int(rng.integers(0, requested_features))]
            probability = 1 / (1 + np.exp(-driver))
            probability *= missing_fraction / max(float(probability.mean()), 1e-6)
            mask = rng.random(raw.shape) < np.clip(probability[:, None], 0, 0.8)
        raw = raw.mask(mask)
        # The latent mechanism retains its pre-missing values; missingness is observation-side.
    return (
        raw,
        numeric,
        irrelevant,
        duplicates,
        categorical,
        missing_fraction,
        missing_mechanism,
    )


def _has_nonconstant_context_feature(raw: pd.DataFrame, n_context: int) -> bool:
    context = raw.iloc[:n_context]
    for column in context.columns:
        if _series_is_nonconstant(context[column]):
            return True
    return False


def _frame_has_only_finite_or_missing(raw: pd.DataFrame) -> bool:
    for column in raw.columns:
        series = raw[column]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
            finite_or_missing = np.isfinite(values) | pd.isna(series).to_numpy()
            if not bool(finite_or_missing.all()):
                return False
    return True


def _apply_target_regime(
    rng: np.random.Generator,
    base: np.ndarray,
    regime: TargetRegime,
) -> tuple[np.ndarray, float, float, int | None, float]:
    amplitude = float(np.exp(rng.uniform(np.log(0.1), np.log(10.0))))
    offset = float(rng.normal(scale=3.0 * amplitude))
    levels: int | None = None
    if regime == "regular":
        values = offset + amplitude * base
        reference_scale = amplitude
    elif regime == "bounded":
        values = offset + amplitude * np.tanh(base)
        reference_scale = amplitude
    elif regime == "discontinuous":
        levels = int(rng.integers(2, 9))
        thresholds = np.sort(rng.uniform(-1.5, 1.5, size=levels - 1))
        level_values = rng.normal(scale=amplitude, size=levels) + offset
        values = level_values[np.digitize(base, thresholds)]
        reference_scale = amplitude
    elif regime == "quantized":
        levels = int(rng.integers(4, 65))
        bounded = np.tanh(base)
        codes = np.clip(np.floor((bounded + 1) * levels / 2), 0, levels - 1)
        values = offset + amplitude * (codes / max(levels - 1, 1) * 2 - 1)
        reference_scale = amplitude
    elif regime == "near_constant":
        factor = float(np.exp(rng.uniform(np.log(1e-3), np.log(5e-2))))
        values = offset + amplitude * factor * np.tanh(base)
        reference_scale = max(amplitude * factor, 1e-6)
    elif regime == "heavy_tailed":
        transformed = (
            np.sign(base) * np.expm1(np.minimum(np.abs(base), 4.0)) / np.expm1(2.0)
        )
        values = offset + amplitude * transformed
        reference_scale = amplitude
    else:
        raise ValueError(regime)
    values = _soft_clip(values, 1e5)
    _require_finite(values, "nonfinite_episode")
    return values, amplitude, offset, levels, reference_scale


def _sample_noise(
    rng: np.random.Generator,
    numeric_x: np.ndarray,
    regime: NoiseRegime,
    reference_scale: float,
) -> tuple[np.ndarray, float]:
    n = len(numeric_x)
    if regime == "near_zero":
        ratio = float(np.exp(rng.uniform(np.log(1e-4), np.log(1e-2))))
        standardized = rng.normal(size=n)
    elif regime == "high_noise":
        ratio = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        standardized = rng.normal(size=n)
    elif regime == "gaussian":
        ratio = float(np.exp(rng.uniform(np.log(0.03), np.log(0.5))))
        standardized = rng.normal(size=n)
    elif regime == "student_t":
        ratio = float(np.exp(rng.uniform(np.log(0.05), np.log(1.0))))
        degrees = float(rng.integers(3, 9))
        standardized = rng.standard_t(degrees, size=n) / np.sqrt(
            degrees / (degrees - 2)
        )
    elif regime == "skewed":
        ratio = float(np.exp(rng.uniform(np.log(0.05), np.log(1.0))))
        sigma = float(rng.uniform(0.4, 1.2))
        raw = rng.lognormal(mean=-0.5 * sigma**2, sigma=sigma, size=n)
        standardized = (raw - 1.0) / np.sqrt(np.exp(sigma**2) - 1.0)
    elif regime == "asymmetric_contamination":
        ratio = float(np.exp(rng.uniform(np.log(0.03), np.log(0.5))))
        probability = float(rng.uniform(0.01, 0.08))
        magnitude = float(rng.uniform(10.0, 50.0))
        indicator = (rng.random(n) < probability).astype(float)
        # (I-p)*m has exact distributional mean zero; no empirical centring.
        standardized = rng.normal(size=n) + (indicator - probability) * magnitude
    elif regime == "heteroscedastic":
        ratio = float(np.exp(rng.uniform(np.log(0.05), np.log(1.0))))
        if numeric_x.shape[1]:
            driver = numeric_x[:, int(rng.integers(0, numeric_x.shape[1]))]
        else:
            driver = rng.normal(size=n)
        local_scale = 0.2 + 1.8 / (1 + np.exp(-np.clip(driver, -8, 8)))
        standardized = rng.normal(size=n) * local_scale
    else:
        raise ValueError(regime)
    scale = max(float(reference_scale), 1e-6) * ratio
    noise = (scale * standardized).astype(np.float32)
    _require_finite(noise, "nonfinite_episode")
    return noise, scale


class SCMGenerator:
    """Deterministic online stream of broad latent-SCM episodes."""

    def __init__(
        self,
        *,
        base_seed: int,
        real_x_cache: str | Path | None = None,
        real_x_split: CC18Split = "train",
        real_x_probability: float = 0.0,
        context_min: int = 8,
        context_max: int = 2_048,
        query_choices: tuple[int, ...] = (32, 64, 128, 256),
        query_pool_size: int | None = None,
        feature_min: int = 1,
        feature_max: int = 160,
        cell_budget: int = 75_000,
        forced_target_regime: TargetRegime | None = None,
        forced_noise_regime: NoiseRegime | None = None,
        forced_source: EpisodeSource | None = None,
        feature_mode: str | None = None,
    ) -> None:
        self.base_seed = int(base_seed)
        self.real_x_probability = float(real_x_probability)
        self.context_min = int(context_min)
        self.context_max = int(context_max)
        self.query_choices = tuple(map(int, query_choices))
        self.query_pool_size = None if query_pool_size is None else int(query_pool_size)
        if self.query_pool_size is not None and self.query_pool_size < 1:
            raise ValueError("query_pool_size must be positive.")
        self.feature_min = int(feature_min)
        self.feature_max = int(feature_max)
        self.cell_budget = int(cell_budget)
        self.forced_target_regime = forced_target_regime
        self.forced_noise_regime = forced_noise_regime
        self.forced_source = forced_source
        self.feature_mode = feature_mode
        self.real_x_pool = (
            CC18XPool(real_x_cache, split=real_x_split)
            if real_x_cache is not None
            else None
        )
        if (
            self.real_x_probability > 0 or forced_source == "real_x"
        ) and self.real_x_pool is None:
            raise ValueError("forced_source='real_x' requires real_x_cache.")

    def _sample_shape(self, rng: np.random.Generator) -> tuple[int, int, int]:
        if rng.random() < 0.5:
            n_context = int(
                np.exp(
                    rng.uniform(np.log(self.context_min), np.log(self.context_max + 1))
                )
            )
        else:
            n_context = int(rng.integers(self.context_min, self.context_max + 1))
        n_query = int(rng.choice(self.query_choices))
        max_features_for_cells = max(1, self.cell_budget // (n_context + n_query))
        upper = max(self.feature_min, min(self.feature_max, max_features_for_cells))
        n_features = int(rng.integers(self.feature_min, upper + 1))
        return n_context, n_query, n_features

    def _sample_once(
        self,
        step: int,
        resample_attempt: int,
        *,
        rejected_all_constant_context: int = 0,
        rejected_nonfinite: int = 0,
    ) -> SCMEpisode:
        seed = (
            self.base_seed + 1_000_003 * int(step) + 100_000_007 * int(resample_attempt)
        )
        shape_rng = _rng(seed, 1)
        graph_rng = _rng(seed, 2)
        feature_rng = _rng(seed, 3)
        target_rng = _rng(seed, 4)
        noise_rng = _rng(seed, 5)
        n_context, nominal_n_query, n_features = self._sample_shape(shape_rng)
        n_query = (
            nominal_n_query if self.query_pool_size is None else self.query_pool_size
        )
        n_rows = n_context + n_query
        source: EpisodeSource
        if self.forced_source is not None:
            source = self.forced_source
        elif (
            self.real_x_pool is not None
            and shape_rng.random() < self.real_x_probability
        ):
            source = "real_x"
        else:
            source = "synthetic"

        source_entry: CC18Entry | None = None
        if source == "real_x":
            if self.real_x_pool is None:
                raise RuntimeError(
                    "A real-X episode was requested without a CC18 cache."
                )
            raw_frame, source_entry = self.real_x_pool.sample(
                graph_rng, n_rows=n_rows, n_features=n_features
            )
            numeric_observed = _numeric_view(raw_frame, graph_rng)
            _require_finite(numeric_observed, "nonfinite_episode")
            # Real X are roots; a generated hidden SCM defines the independent latent target.
            (
                _,
                independent_target,
                mapping_counts,
                correlated_roots,
                sparse_interaction_nodes,
            ) = _latent_scm(
                graph_rng, n_rows=n_rows, n_observed=max(1, min(16, n_features))
            )
            active = graph_rng.choice(
                numeric_observed.shape[1],
                size=max(
                    1, min(numeric_observed.shape[1], int(graph_rng.integers(1, 9)))
                ),
                replace=False,
            )
            real_component = _mapped_node(
                graph_rng,
                numeric_observed[:, active],
                str(graph_rng.choice(("tanh", "rff", "gp", "forest"))),
            )
            base_target = 0.8 * real_component + 0.2 * independent_target
            _require_finite(base_target, "nonfinite_episode")
        else:
            (
                numeric_observed,
                base_target,
                mapping_counts,
                correlated_roots,
                sparse_interaction_nodes,
            ) = _latent_scm(graph_rng, n_rows=n_rows, n_observed=n_features)
            raw_frame = pd.DataFrame(
                numeric_observed, columns=[f"x{i}" for i in range(n_features)]
            )

        (
            raw_frame,
            numeric_observed,
            irrelevant,
            duplicates,
            categorical,
            missing_fraction,
            missing_mechanism,
        ) = _augment_observed_features(
            feature_rng,
            raw_frame,
            numeric_observed,
            n_context=n_context,
            requested_features=n_features,
            feature_mode=self.feature_mode,
        )
        if not _frame_has_only_finite_or_missing(raw_frame):
            raise ValueError("nonfinite_episode")
        _require_finite(numeric_observed, "nonfinite_episode")
        if not _has_nonconstant_context_feature(raw_frame, n_context):
            raise ValueError("all_constant_context_features")

        target_regime = self.forced_target_regime or str(
            target_rng.choice(TARGET_REGIMES, p=TARGET_WEIGHTS)
        )
        noise_regime = self.forced_noise_regime or str(
            noise_rng.choice(NOISE_REGIMES, p=NOISE_WEIGHTS)
        )
        f_all, amplitude, offset, levels, reference_scale = _apply_target_regime(
            target_rng,
            base_target,
            target_regime,  # type: ignore[arg-type]
        )
        noise, noise_scale = _sample_noise(
            noise_rng,
            numeric_observed[:n_context],
            noise_regime,  # type: ignore[arg-type]
            reference_scale,
        )
        f_context = f_all[:n_context].astype(np.float32)
        f_query = f_all[n_context:].astype(np.float32)
        y_context = f_context + noise
        _require_finite(f_context, "nonfinite_episode")
        _require_finite(f_query, "nonfinite_episode")
        _require_finite(y_context, "nonfinite_episode")
        X_context = raw_frame.iloc[:n_context].reset_index(drop=True)
        X_query = raw_frame.iloc[n_context:].reset_index(drop=True)
        config = SCMEpisodeConfig(
            generator_version="scm",
            source=source,
            source_task_id=source_entry.task_id if source_entry else None,
            source_dataset=source_entry.dataset if source_entry else None,
            n_context=n_context,
            n_query=n_query,
            n_features=n_features,
            cells=(n_context + n_query) * n_features,
            target_regime=target_regime,  # type: ignore[arg-type]
            noise_regime=noise_regime,  # type: ignore[arg-type]
            latent_amplitude=amplitude,
            latent_offset=offset,
            noise_scale=noise_scale,
            noise_sample_mean=float(np.mean(noise)),
            noise_sample_std=float(np.std(noise)),
            noise_max_abs=float(np.max(np.abs(noise))),
            latent_context_std=float(np.std(f_context)),
            latent_query_std=float(np.std(f_query)),
            target_levels=levels,
            mapping_counts=mapping_counts,
            correlated_roots=correlated_roots,
            sparse_interaction_nodes=sparse_interaction_nodes,
            irrelevant_features=irrelevant,
            duplicate_features=duplicates,
            categorical_features=categorical,
            missing_fraction=missing_fraction,
            missing_mechanism=missing_mechanism,
            query_shift=0.0,
            resample_attempts=resample_attempt,
            rejected_all_constant_context=rejected_all_constant_context,
            rejected_nonfinite=rejected_nonfinite,
        )
        return SCMEpisode(
            batch=EpiRegressorBatch(
                X_context_raw=X_context,  # type: ignore[arg-type]
                y_context_noisy_raw=y_context,
                X_query_raw=X_query,  # type: ignore[arg-type]
                f_query_oracle_raw=f_query,
            ),
            config=config,
            seed=seed,
        )

    def sample(self, step: int) -> SCMEpisode:
        max_resample_attempts = 64
        rejected_all_constant_context = 0
        rejected_nonfinite = 0
        for attempt in range(max_resample_attempts):
            try:
                return self._sample_once(
                    step,
                    attempt,
                    rejected_all_constant_context=rejected_all_constant_context,
                    rejected_nonfinite=rejected_nonfinite,
                )
            except ValueError as error:
                reason = str(error)
                if reason == "all_constant_context_features":
                    rejected_all_constant_context += 1
                    continue
                if reason in {"nonfinite_scm_node", "nonfinite_episode"}:
                    rejected_nonfinite += 1
                    continue
                else:
                    raise
        raise RuntimeError(
            "SCM generator failed to draw a TabPFN-valid episode after "
            f"{max_resample_attempts} deterministic resample attempts."
        )


def make_stress_generator(
    *,
    base_seed: int,
    stress: str,
    real_x_cache: str | Path | None = None,
    real_x_split: CC18Split = "audit",
) -> SCMGenerator:
    target: TargetRegime = "regular"
    noise: NoiseRegime = "gaussian"
    source: EpisodeSource = "synthetic"
    feature_mode = "clean"
    if stress in TARGET_REGIMES:
        target = stress  # type: ignore[assignment]
    elif stress == "heavy_tail_noise":
        noise = "student_t"
    elif stress == "asymmetric_extreme_outlier":
        noise = "asymmetric_contamination"
    elif stress in NOISE_REGIMES:
        noise = stress  # type: ignore[assignment]
    elif stress == "categorical_missing":
        feature_mode = "categorical_missing"
    elif stress != "regular_control":
        raise ValueError(f"Unknown stress slice: {stress}")
    return SCMGenerator(
        base_seed=base_seed,
        real_x_cache=real_x_cache,
        real_x_split=real_x_split,
        real_x_probability=0.0,
        forced_target_regime=target,
        forced_noise_regime=noise,
        forced_source=source,
        feature_mode=feature_mode,
    )
