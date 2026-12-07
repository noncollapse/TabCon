"""Online synthetic regression tasks with an explicit latent-mean oracle.

The exact private TabPFN v3 pretraining generator is not distributed in the
inference repository. This generator follows the public PFN recipe: sample a
data-generating mechanism, draw a fresh context/query table, and discard the
task after one optimizer step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from tabcon.models.epihead import EpiRegressorBatch

Family = Literal["scm", "bnn", "tree", "rff", "mlp", "gp"]
Noise = Literal["gaussian", "student_t", "heteroscedastic", "contaminated"]


@dataclass(frozen=True)
class EpisodeConfig:
    n_context: int
    n_query: int
    n_features: int
    family: Family
    noise: Noise
    noise_scale: float
    query_shift: float = 0.0


@dataclass(frozen=True)
class GeneratedEpisode:
    batch: EpiRegressorBatch
    config: EpisodeConfig
    seed: int


def _sample_x(
    rng: np.random.Generator,
    n_rows: int,
    n_features: int,
) -> np.ndarray:
    latent_dim = max(2, min(8, n_features // 2 + 1))
    latent = rng.normal(size=(n_rows, latent_dim))
    loading = rng.normal(size=(latent_dim, n_features)) / np.sqrt(latent_dim)
    independent = rng.normal(size=(n_rows, n_features))
    X = 0.65 * (latent @ loading) + 0.35 * independent

    # Sparse nonlinear DAG propagation, matching the public SCM spirit.
    for child in range(1, n_features):
        possible = np.arange(child)
        n_parents = min(len(possible), int(rng.integers(0, 4)))
        if n_parents:
            parents = rng.choice(possible, size=n_parents, replace=False)
            weights = rng.normal(scale=0.4, size=n_parents)
            X[:, child] += np.tanh(X[:, parents]) @ weights

    scales = np.exp(rng.uniform(-0.8, 0.8, size=n_features))
    offsets = rng.normal(scale=1.5, size=n_features)
    X = X * scales + offsets
    return X.astype(np.float32)


def _function_values(
    rng: np.random.Generator,
    X_all: np.ndarray,
    family: Family,
    *,
    n_context: int,
) -> np.ndarray:
    X = X_all.astype(np.float64)
    n_features = X.shape[1]
    active = rng.choice(
        n_features,
        size=max(1, min(n_features, int(rng.integers(1, min(9, n_features + 1))))),
        replace=False,
    )

    if family == "scm":
        weights = rng.normal(size=len(active))
        f = np.tanh(X[:, active]) @ weights
        if len(active) >= 2:
            f += 0.5 * X[:, active[0]] * np.tanh(X[:, active[1]])
    elif family == "bnn":
        hidden = int(rng.integers(8, 33))
        w1 = rng.normal(scale=1 / np.sqrt(len(active)), size=(len(active), hidden))
        b1 = rng.normal(scale=0.4, size=hidden)
        w2 = rng.normal(scale=1 / np.sqrt(hidden), size=hidden)
        f = np.tanh(X[:, active] @ w1 + b1) @ w2
    elif family == "tree":
        f = np.zeros(X.shape[0], dtype=np.float64)
        for _ in range(int(rng.integers(3, 9))):
            feature = int(rng.choice(active))
            threshold = float(
                np.quantile(X[:n_context, feature], rng.uniform(0.15, 0.85))
            )
            value = float(rng.normal())
            f += value * (X[:, feature] > threshold)
        if len(active) >= 2:
            f += rng.normal() * (
                (X[:, active[0]] > np.median(X[:n_context, active[0]]))
                & (X[:, active[1]] < np.median(X[:n_context, active[1]]))
            )
    elif family == "rff":
        n_freq = int(rng.integers(16, 49))
        omega = rng.normal(scale=0.7, size=(len(active), n_freq))
        phase = rng.uniform(0, 2 * np.pi, size=n_freq)
        weights = rng.normal(scale=1 / np.sqrt(n_freq), size=n_freq)
        f = np.cos(X[:, active] @ omega + phase) @ weights
    elif family == "mlp":
        widths = (24, 16, 8)
        hidden_values = X[:, active]
        in_dim = len(active)
        for width in widths:
            weight = rng.normal(scale=1 / np.sqrt(in_dim), size=(in_dim, width))
            bias = rng.normal(scale=0.25, size=width)
            hidden_values = np.maximum(hidden_values @ weight + bias, 0.0)
            in_dim = width
        f = hidden_values @ rng.normal(scale=1 / np.sqrt(in_dim), size=in_dim)
    elif family == "gp":
        # Low-rank inducing-point RBF draw for held-out function audits.
        rank = int(rng.integers(12, 33))
        centres = rng.normal(size=(rank, len(active)))
        length_scale = float(rng.uniform(0.25, 3.0))
        squared_distance = ((X[:, None, active] - centres[None, :, :]) ** 2).sum(axis=2)
        features = np.exp(-0.5 * squared_distance / length_scale**2)
        f = features @ rng.normal(scale=1 / np.sqrt(rank), size=rank)
    else:
        raise ValueError(f"Unknown family: {family}")

    f = np.asarray(f, dtype=np.float64)
    context_mean = f[:n_context].mean()
    context_std = max(f[:n_context].std(), 1e-6)
    f = (f - context_mean) / context_std
    amplitude = float(np.exp(rng.uniform(-0.5, 0.8)))
    offset = float(rng.normal(scale=2.0))
    return (amplitude * f + offset).astype(np.float32)


def _sample_noise(
    rng: np.random.Generator,
    X: np.ndarray,
    kind: Noise,
    scale: float,
) -> np.ndarray:
    n = X.shape[0]
    if kind == "gaussian":
        noise = rng.normal(size=n)
    elif kind == "student_t":
        degrees = float(rng.integers(3, 9))
        noise = rng.standard_t(degrees, size=n)
        noise /= np.sqrt(degrees / (degrees - 2))
    elif kind == "heteroscedastic":
        driver = X[:, int(rng.integers(0, X.shape[1]))].astype(np.float64)
        driver = (driver - np.median(driver)) / max(np.std(driver), 1e-6)
        local_scale = 0.35 + 1.3 / (1 + np.exp(-driver))
        noise = rng.normal(size=n) * local_scale
    elif kind == "contaminated":
        is_outlier = rng.random(n) < 0.08
        noise = rng.normal(size=n)
        noise[is_outlier] = rng.normal(scale=5.0, size=is_outlier.sum())
    else:
        raise ValueError(f"Unknown noise: {kind}")
    # Numerical centring preserves the episode's exact zero-mean convention.
    noise = noise - noise.mean()
    return (scale * noise).astype(np.float32)


class PFNEpisodeGenerator:
    """Infinite deterministic-by-seed stream of disposable regression tasks."""

    function_values = staticmethod(_function_values)

    def __init__(
        self,
        *,
        base_seed: int,
        n_context_choices: tuple[int, ...] = (32, 64, 128, 256),
        n_query: int = 64,
        n_feature_choices: tuple[int, ...] = (4, 8, 16, 32),
        families: tuple[Family, ...] = ("scm", "bnn", "tree"),
        noises: tuple[Noise, ...] = (
            "gaussian",
            "student_t",
            "heteroscedastic",
            "contaminated",
        ),
        query_shift_probability: float = 0.0,
    ) -> None:
        self.base_seed = int(base_seed)
        self.n_context_choices = n_context_choices
        self.n_query = int(n_query)
        self.n_feature_choices = n_feature_choices
        self.families = families
        self.noises = noises
        self.query_shift_probability = float(query_shift_probability)

    def sample(self, step: int) -> GeneratedEpisode:
        seed = self.base_seed + 1_000_003 * int(step)
        rng = np.random.default_rng(seed)
        n_context = int(rng.choice(self.n_context_choices))
        n_features = int(rng.choice(self.n_feature_choices))
        family = str(rng.choice(self.families))
        noise = str(rng.choice(self.noises))
        noise_scale = float(np.exp(rng.uniform(np.log(0.05), np.log(1.0))))
        shift = (
            float(rng.uniform(0.5, 2.0))
            if rng.random() < self.query_shift_probability
            else 0.0
        )

        # One P_X mechanism is sampled per task and shared by context/query.
        X_all = _sample_x(rng, n_context + self.n_query, n_features)
        X_context = X_all[:n_context]
        X_query = X_all[n_context:].copy()
        if shift:
            shifted = rng.choice(
                n_features,
                size=max(1, n_features // 4),
                replace=False,
            )
            context_scale = np.maximum(X_context.std(axis=0), 1e-6)
            X_query[:, shifted] += shift * context_scale[shifted]
            X_all = np.concatenate([X_context, X_query], axis=0)
        f_all = self.function_values(
            rng,
            X_all,
            family=family,  # type: ignore[arg-type]
            n_context=n_context,
        )
        f_context = f_all[:n_context]
        f_query = f_all[n_context:]
        y_context = f_context + _sample_noise(rng, X_context, noise, noise_scale)  # type: ignore[arg-type]

        config = EpisodeConfig(
            n_context=n_context,
            n_query=self.n_query,
            n_features=n_features,
            family=family,  # type: ignore[arg-type]
            noise=noise,  # type: ignore[arg-type]
            noise_scale=noise_scale,
            query_shift=shift,
        )
        batch = EpiRegressorBatch(
            X_context_raw=X_context,
            y_context_noisy_raw=y_context.astype(np.float32),
            X_query_raw=X_query,
            f_query_oracle_raw=f_query.astype(np.float32),
        )
        return GeneratedEpisode(batch=batch, config=config, seed=seed)
