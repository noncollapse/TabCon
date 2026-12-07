"""Shared deterministic utilities for EpiHead training."""

from __future__ import annotations

import math
import importlib.metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tabcon.data.scm_generator import SCMGenerator


def environment_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in (
        "tabpfn",
        "torch",
        "numpy",
        "pandas",
        "openml",
        "catboost",
        "scikit-learn",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def parse_estimator_choices(value: str) -> tuple[int, ...]:
    choices = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not choices or any(choice < 1 for choice in choices):
        raise ValueError("Estimator choices must be positive comma-separated integers.")
    return choices


def estimator_count_for_step(
    *,
    seed: int,
    step: int,
    fixed: int,
    choices: tuple[int, ...],
) -> int:
    if len(choices) == 1:
        return choices[0]
    rng = np.random.default_rng(np.random.SeedSequence([seed, step, 77_031]))
    return int(rng.choice(choices))


def make_generator(
    *,
    seed: int,
    n_query: int | None,
    real_x_cache: Path | None,
    real_x_split: str,
    real_x_probability: float,
) -> SCMGenerator:
    query_choices = (32, 64, 128, 256) if n_query is None else (n_query,)
    return SCMGenerator(
        base_seed=seed,
        real_x_cache=real_x_cache,
        real_x_split=real_x_split,  # type: ignore[arg-type]
        real_x_probability=real_x_probability,
        query_choices=query_choices,
    )


def generated_metadata(generated: Any) -> dict[str, Any]:
    config = generated.config
    if hasattr(generated, "metadata"):
        return generated.metadata()
    from dataclasses import asdict

    return {"seed": generated.seed, **asdict(config)}


def warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_updates: int,
    warmup_fraction: float,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    total_updates = max(1, int(total_updates))
    warmup_updates = max(1, int(round(total_updates * warmup_fraction)))

    def factor(update: int) -> float:
        if update < warmup_updates:
            return max((update + 1) / warmup_updates, 1 / warmup_updates)
        progress = (update - warmup_updates) / max(total_updates - warmup_updates, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def assert_backbone_gradients_absent(base_regressor: Any) -> None:
    offenders = [
        name
        for model_index, model in enumerate(base_regressor.models_)
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    ]
    if offenders:
        raise RuntimeError(
            "Frozen TabPFN backbone received gradients: " + ", ".join(offenders[:5])
        )


def assert_nonzero_head_gradient(head_module: torch.nn.Module) -> None:
    squared_norm = sum(
        float(parameter.grad.detach().float().square().sum().item())
        for parameter in head_module.parameters()
        if parameter.grad is not None
    )
    if not math.isfinite(squared_norm) or squared_norm <= 0.0:
        raise RuntimeError("EpiHead did not receive a finite non-zero gradient.")


@torch.no_grad()
def evaluate_composite(
    model: Any,
    *,
    head: str,
    seed: int,
    in_prior_episodes: int,
    real_x_cache: Path | None,
    formal_n_estimators: int = 8,
) -> dict[str, float]:
    """Evaluate the preregistered fast validation composite in-place.

    This composite is intentionally synthetic-only.  CC18 real-X semisynthetic
    episodes are reserved for post-selection audit and must not influence
    checkpoint or estimator-strategy selection.
    """
    from tabcon.data.pfn_episode_generator import PFNEpisodeGenerator
    from tabcon.data.scm_generator import make_stress_generator
    from tabcon.data.stress import STRESSES, native_metrics
    from tabcon.metrics import evaluate_oracle_batch

    previous_estimators = int(model.base_regressor.n_estimators)
    model.base_regressor.n_estimators = int(formal_n_estimators)
    if head != "bar":
        raise ValueError("Only the bar-distribution EpiHead is supported.")
    head_module = model.epi_head
    was_training = bool(head_module.training)
    head_module.eval()
    generators: list[tuple[str, Any, int]] = [
        (
            "in_prior",
            SCMGenerator(base_seed=seed, real_x_probability=0.0),
            in_prior_episodes,
        ),
        (
            "heldout_function",
            PFNEpisodeGenerator(
                base_seed=seed + 100_000,
                n_context_choices=(32, 64, 128, 256),
                n_query=64,
                n_feature_choices=(4, 8, 16, 32),
                families=("rff", "mlp", "gp"),
                query_shift_probability=0.25,
            ),
            in_prior_episodes,
        ),
    ]
    for stress in STRESSES:
        generators.append(
            (
                f"stress:{stress}",
                make_stress_generator(base_seed=seed + 200_000, stress=stress),
                max(1, in_prior_episodes // 4),
            )
        )
    _ = real_x_cache  # Kept for API compatibility; never used for selection.
    suite_values: dict[str, list[dict[str, float]]] = {}
    try:
        for suite, generator, count in generators:
            values: list[dict[str, float]] = []
            for episode_index in range(count):
                batch = generator.sample(episode_index).batch
                metrics = evaluate_oracle_batch(model, batch)
                native = native_metrics(model.base_regressor, batch)
                nll = float(metrics["nll"])
                native_nll = float(native["nll"])
                values.append(
                    {
                        "nll": nll,
                        "coverage_95": float(metrics["coverage_95"]),
                        "delta_nll": (
                            float(nll - native_nll)
                            if np.isfinite(nll) and np.isfinite(native_nll)
                            else float("nan")
                        ),
                    }
                )
            suite_values[suite] = values
    finally:
        model.base_regressor.n_estimators = previous_estimators
        if was_training:
            head_module.train()
    suite_delta = {}
    for suite, rows in suite_values.items():
        finite_deltas = [
            row["delta_nll"] for row in rows if np.isfinite(row["delta_nll"])
        ]
        suite_delta[suite] = (
            float(np.mean(finite_deltas)) if finite_deltas else float("inf")
        )
    suite_coverage = {
        suite: float(np.mean([row["coverage_95"] for row in rows]))
        for suite, rows in suite_values.items()
    }
    macro_error = float(
        np.mean([abs(value - 0.95) for value in suite_coverage.values()])
    )
    stress_error = max(
        (
            abs(value - 0.95)
            for suite, value in suite_coverage.items()
            if suite.startswith("stress:")
        ),
        default=0.0,
    )
    all_candidate_metrics_finite = bool(
        all(
            np.isfinite(row["nll"]) and np.isfinite(row["coverage_95"])
            for rows in suite_values.values()
            for row in rows
        )
    )
    finite_suite_deltas = [
        value for value in suite_delta.values() if np.isfinite(value)
    ]
    selection_score = (
        float(np.mean(finite_suite_deltas)) if finite_suite_deltas else float("inf")
    )
    return {
        "selection_score": selection_score,
        "macro_coverage_error_95": macro_error,
        "max_stress_coverage_error_95": float(stress_error),
        "cc18_validation_included": 0.0,
        "selection_eligible": float(
            all_candidate_metrics_finite
            and np.isfinite(selection_score)
            and macro_error <= 0.05
            and stress_error <= 0.10
        ),
        "nll_mean": float(
            np.mean([row["nll"] for rows in suite_values.values() for row in rows])
        ),
    }
