"""Context-by-query latency grid for TabCon paper baselines.

The benchmark excludes one-time checkpoint loading, but includes all
task-specific preparation, fitting, routing, and interval prediction. Each
method runs in its own subprocess so peak CPU/GPU memory remains attributable.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import platform
import resource
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable
import numpy as np
import torch
from tabcon.data.pfn_episode_generator import PFNEpisodeGenerator
from tabcon.evaluation.common import (
    AMP_B,
    AMP_GRID_SIZE,
    AMP_N,
    AMP_RHO,
    COVERAGES,
    Evaluator,
    TabConPredictor,
    SystemSpec,
    make_base,
    quantile_levels,
)
from tabcon.baselines.amp import amp_mean_draws_from_tabpfn
from tabcon.models.backbone import reuse_loaded_model_specs
from tabcon.baselines.wald import evaluate_batch as evaluate_wald_batch

NEURAL_METHODS = ("Native", "Global", "TabCon", "AMP", "Bootstrap")
CLASSICAL_METHODS = ("Linear-Wald-HC3", "RFF-Wald-HC3")
METHODS = (*CLASSICAL_METHODS, "Native", "Global", "TabCon", "AMP", "Bootstrap")
FINAL_REGISTRY_NAME = "TabCon"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--selected-systems", type=Path, required=True)
    parser.add_argument("--method", choices=(*METHODS, "all"), default="all")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--context-sizes", type=int, nargs="+", default=[64, 128, 256, 512, 1024]
    )
    parser.add_argument("--query-sizes", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--feature-count", type=int, default=16)
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--warmup-repetitions", type=int, default=1)
    parser.add_argument("--n-estimators", type=int, default=8)
    parser.add_argument("--bootstrap-repeats", type=int, default=50)
    parser.add_argument("--coverages", type=float, nargs="+", default=list(COVERAGES))
    parser.add_argument("--amp-b", type=int, default=AMP_B)
    parser.add_argument("--amp-n", type=int, default=AMP_N)
    parser.add_argument("--amp-rho", type=float, default=AMP_RHO)
    parser.add_argument("--amp-grid-size", type=int, default=AMP_GRID_SIZE)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def method_slug(method: str) -> str:
    return method.lower().replace("-", "_").replace(" ", "_")


def cuda_sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def timed_call(
    function: Callable[[], Any], device: str
) -> tuple[Any, dict[str, float]]:
    cuda_enabled = device.startswith("cuda") and torch.cuda.is_available()
    if cuda_enabled:
        cuda_sync(device)
        torch.cuda.reset_peak_memory_stats()
        start_allocated = torch.cuda.memory_allocated()
        start_reserved = torch.cuda.memory_reserved()
    else:
        start_allocated = 0
        start_reserved = 0
    started = time.perf_counter()
    value = function()
    cuda_sync(device)
    elapsed = time.perf_counter() - started
    if cuda_enabled:
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
    else:
        peak_allocated = 0
        peak_reserved = 0
    mib = float(1024**2)
    return (
        value,
        {
            "seconds": float(elapsed),
            "peak_allocated_mb": float(peak_allocated / mib),
            "peak_reserved_mb": float(peak_reserved / mib),
            "incremental_peak_allocated_mb": float(
                max(0, peak_allocated - start_allocated) / mib
            ),
            "incremental_peak_reserved_mb": float(
                max(0, peak_reserved - start_reserved) / mib
            ),
        },
    )


def combine_phase_stats(*phases: dict[str, float]) -> dict[str, float]:
    return {
        "seconds": float(sum((phase["seconds"] for phase in phases))),
        "peak_allocated_mb": float(
            max((phase["peak_allocated_mb"] for phase in phases))
        ),
        "peak_reserved_mb": float(max((phase["peak_reserved_mb"] for phase in phases))),
        "incremental_peak_allocated_mb": float(
            max((phase["incremental_peak_allocated_mb"] for phase in phases))
        ),
        "incremental_peak_reserved_mb": float(
            max((phase["incremental_peak_reserved_mb"] for phase in phases))
        ),
    }


def quantiles_are_finite(quantiles: dict[float, np.ndarray]) -> bool:
    return bool(
        quantiles
        and all((np.isfinite(np.asarray(value)).all() for value in quantiles.values()))
    )


def build_evaluator(
    method: str, *, registry: dict[str, Any], device: str, n_estimators: int, seed: int
) -> Any:
    if method in CLASSICAL_METHODS:
        return None
    final = registry["systems"][FINAL_REGISTRY_NAME]
    if method == "Native":
        return Evaluator(
            SystemSpec("Native", "native"),
            device=device,
            n_estimators=n_estimators,
            seed=seed,
        )
    if method == "Global":
        return Evaluator(
            SystemSpec(
                "Global",
                "bar",
                checkpoint=str(final["source_checkpoint"]),
                target_mode="residual_mean",
            ),
            device=device,
            n_estimators=n_estimators,
            seed=seed,
        )
    if method == "TabCon":
        return TabConPredictor(
            SystemSpec(
                FINAL_REGISTRY_NAME,
                str(final["kind"]),
                checkpoint=str(final["checkpoint"]),
                target_mode="residual_mean",
                source_checkpoint=str(final["source_checkpoint"]),
                expert_checkpoint=str(final["expert_checkpoint"]),
            ),
            device=device,
            n_estimators=n_estimators,
            seed=seed,
        )
    if method == "Bootstrap":
        return make_base(device=device, n_estimators=n_estimators, seed=seed)
    if method == "AMP":
        return make_base(device=device, n_estimators=n_estimators, seed=seed)
    raise ValueError(method)


def evaluator_fit(evaluator: Any, batch: Any) -> None:
    evaluator._fit_and_load(batch)


def evaluator_quantiles(
    method: str, evaluator: Any, batch: Any, levels: list[float]
) -> dict[float, np.ndarray]:
    if method == "Native":
        values = evaluator.model.predict(
            batch.X_query_raw, output_type="quantiles", quantiles=list(levels)
        )
        return {float(level): np.asarray(value) for level, value in zip(levels, values)}
    if method == "Global":
        values = evaluator.model.predict_f_quantiles(batch.X_query_raw, tuple(levels))
        return {float(level): np.asarray(values[float(level)]) for level in levels}
    if method == "TabCon":
        quantiles, _, _ = evaluator._compute_fitted(
            batch, tuple(levels), query_chunk_size=len(batch.f_query_oracle_raw)
        )
        return quantiles
    raise ValueError(f"Evaluator quantiles are unavailable for {method}.")


def reuse_fitted_checkpoint_modules(
    method: str, model: Any, reuse_state: dict[str, bool]
) -> None:
    """Keep checkpoint loading outside measured task-specific fits."""
    if reuse_state["loaded"]:
        return
    if method == "Native":
        base = model.model
    elif method in {"Global", "TabCon"}:
        base = model.model.base_regressor
    elif method == "AMP":
        base = model
    else:
        return
    reuse_loaded_model_specs(base)
    reuse_state["loaded"] = True


def amp_quantiles_fitted(
    model: Any,
    batch: Any,
    levels: list[float],
    *,
    seed: int,
    amp_b: int,
    amp_n: int,
    amp_rho: float,
    amp_grid_size: int,
) -> dict[float, np.ndarray]:
    draws = amp_mean_draws_from_tabpfn(
        model,
        batch.X_query_raw,
        n_context=len(batch.X_context_raw),
        n_features=int(batch.X_query_raw.shape[1]),
        seed=seed,
        b_chains=amp_b,
        n_forward=amp_n,
        rho=amp_rho,
        grid_size=amp_grid_size,
    )
    return {float(level): np.quantile(draws, float(level), axis=0) for level in levels}


def bootstrap_episode(
    model: Any,
    batch: Any,
    levels: list[float],
    *,
    repeats: int,
    seed: int,
    device: str,
    reuse_state: dict[str, bool],
) -> tuple[dict[str, float], dict[str, float], bool]:
    rng = np.random.default_rng(seed)
    cold_predictions: list[np.ndarray] = []
    warm_predictions: list[np.ndarray] = []
    cold_phases: list[dict[str, float]] = []
    warm_phases: list[dict[str, float]] = []
    n_context = len(batch.y_context_noisy_raw)
    for repeat in range(repeats):
        indices = rng.integers(0, n_context, size=n_context)
        model.random_state = seed + repeat

        def fit_and_predict() -> np.ndarray:
            model.fit(
                batch.X_context_raw.iloc[indices]
                if hasattr(batch.X_context_raw, "iloc")
                else batch.X_context_raw[indices],
                batch.y_context_noisy_raw[indices],
            )
            if not reuse_state["loaded"]:
                reuse_loaded_model_specs(model)
                reuse_state["loaded"] = True
            return np.asarray(model.predict(batch.X_query_raw, output_type="mean"))

        cold_value, cold_stats = timed_call(fit_and_predict, device)
        warm_value, warm_stats = timed_call(
            lambda: np.asarray(model.predict(batch.X_query_raw, output_type="mean")),
            device,
        )
        cold_predictions.append(cold_value)
        warm_predictions.append(warm_value)
        cold_phases.append(cold_stats)
        warm_phases.append(warm_stats)

    def aggregate(values: list[np.ndarray]) -> dict[float, np.ndarray]:
        stacked = np.stack(values, axis=0)
        return {
            float(level): np.quantile(stacked, float(level), axis=0) for level in levels
        }

    cold_quantiles, cold_aggregate = timed_call(
        lambda: aggregate(cold_predictions), "cpu"
    )
    warm_quantiles, warm_aggregate = timed_call(
        lambda: aggregate(warm_predictions), "cpu"
    )
    cold = combine_phase_stats(*cold_phases)
    warm = combine_phase_stats(*warm_phases)
    cold["seconds"] = float(
        sum((phase["seconds"] for phase in cold_phases)) + cold_aggregate["seconds"]
    )
    warm["seconds"] = float(
        sum((phase["seconds"] for phase in warm_phases)) + warm_aggregate["seconds"]
    )
    return (
        cold,
        warm,
        quantiles_are_finite(cold_quantiles) and quantiles_are_finite(warm_quantiles),
    )


def measure_episode(
    method: str,
    model: Any,
    batch: Any,
    levels: list[float],
    *,
    episode_seed: int,
    args: argparse.Namespace,
    bootstrap_state: dict[str, bool],
    checkpoint_reuse_state: dict[str, bool],
) -> dict[str, Any]:
    router_weights: list[float] | None = None
    executed_experts: list[str] | None = None
    if method in CLASSICAL_METHODS:
        (results, _), cold = timed_call(
            lambda: evaluate_wald_batch(
                batch,
                seed=episode_seed,
                methods=(method,),
                coverages=tuple((float(value) for value in args.coverages)),
                rff_features=64,
                min_residual_df=8,
            ),
            "cpu",
        )
        metrics = results[method]
        fit = {"seconds": float(metrics["fit_seconds"])}
        inference = {"seconds": float(metrics["predict_seconds"])}
        warm = {
            "seconds": float("nan"),
            "peak_allocated_mb": 0.0,
            "peak_reserved_mb": 0.0,
            "incremental_peak_allocated_mb": 0.0,
            "incremental_peak_reserved_mb": 0.0,
        }
        finite = bool(
            np.isfinite(
                [
                    cold["seconds"],
                    metrics["preparation_seconds"],
                    metrics["fit_seconds"],
                    metrics["predict_seconds"],
                ]
            ).all()
        )
    elif method in {"Native", "Global", "TabCon"}:

        def fit_evaluator() -> None:
            evaluator_fit(model, batch)
            reuse_fitted_checkpoint_modules(method, model, checkpoint_reuse_state)

        _, fit = timed_call(fit_evaluator, args.device)
        cold_quantiles, inference = timed_call(
            lambda: evaluator_quantiles(method, model, batch, levels), args.device
        )
        warm_quantiles, warm = timed_call(
            lambda: evaluator_quantiles(method, model, batch, levels), args.device
        )
        cold = combine_phase_stats(fit, inference)
        finite = quantiles_are_finite(cold_quantiles) and quantiles_are_finite(
            warm_quantiles
        )
        if method == "TabCon":
            router_weights = list(model.last_router_weights or ())
            executed_experts = list(model.last_executed_experts or ())
            if len(executed_experts) != 2:
                raise RuntimeError(
                    "TabCon runtime benchmark did not execute exactly two experts."
                )
    elif method == "Bootstrap":
        cold, warm, finite = bootstrap_episode(
            model,
            batch,
            levels,
            repeats=args.bootstrap_repeats,
            seed=episode_seed,
            device=args.device,
            reuse_state=bootstrap_state,
        )
        fit = {"seconds": float("nan")}
        inference = {"seconds": float("nan")}
    elif method == "AMP":

        def fit_amp() -> None:
            model.fit(batch.X_context_raw, batch.y_context_noisy_raw)
            reuse_fitted_checkpoint_modules(method, model, checkpoint_reuse_state)

        _, fit = timed_call(fit_amp, args.device)
        cold_quantiles, inference = timed_call(
            lambda: amp_quantiles_fitted(
                model,
                batch,
                levels,
                seed=episode_seed,
                amp_b=args.amp_b,
                amp_n=args.amp_n,
                amp_rho=args.amp_rho,
                amp_grid_size=args.amp_grid_size,
            ),
            args.device,
        )
        warm_quantiles, warm = timed_call(
            lambda: amp_quantiles_fitted(
                model,
                batch,
                levels,
                seed=episode_seed + 1000003,
                amp_b=args.amp_b,
                amp_n=args.amp_n,
                amp_rho=args.amp_rho,
                amp_grid_size=args.amp_grid_size,
            ),
            args.device,
        )
        cold = combine_phase_stats(fit, inference)
        finite = quantiles_are_finite(cold_quantiles) and quantiles_are_finite(
            warm_quantiles
        )
    else:
        raise ValueError(method)
    query_count = int(len(batch.f_query_oracle_raw))
    warm_seconds = float(warm["seconds"])
    return {
        "method": method,
        "query_count": query_count,
        "context_count": int(batch.X_context_raw.shape[0]),
        "feature_count": int(batch.X_context_raw.shape[1]),
        "new_task_seconds": float(cold["seconds"]),
        "context_fit_seconds": float(fit["seconds"]),
        "cold_query_seconds": float(inference["seconds"]),
        "warm_query_seconds": warm_seconds,
        "warm_queries_per_second": float(
            query_count / warm_seconds if np.isfinite(warm_seconds) else float("nan")
        ),
        "new_task_peak_allocated_mb": float(cold["peak_allocated_mb"]),
        "new_task_peak_reserved_mb": float(cold["peak_reserved_mb"]),
        "new_task_incremental_peak_allocated_mb": float(
            cold["incremental_peak_allocated_mb"]
        ),
        "warm_peak_allocated_mb": float(warm["peak_allocated_mb"]),
        "warm_incremental_peak_allocated_mb": float(
            warm["incremental_peak_allocated_mb"]
        ),
        "finite": bool(finite),
        "router_weights": router_weights,
        "executed_experts": executed_experts,
    }


def operation_counts(method: str, args: argparse.Namespace) -> dict[str, Any]:
    if method in CLASSICAL_METHODS:
        return {
            "tabpfn_estimator_forwards_per_query_call": 0,
            "expert_types_executed": 0,
            "expert_estimator_forwards_per_query_call": 0,
            "router_calls_per_query_call": 0,
            "fit_type": method,
        }
    if method == "Native":
        return {
            "tabpfn_estimator_forwards_per_query_call": args.n_estimators,
            "expert_types_executed": 0,
            "expert_estimator_forwards_per_query_call": 0,
            "router_calls_per_query_call": 0,
        }
    if method == "Global":
        return {
            "tabpfn_estimator_forwards_per_query_call": args.n_estimators,
            "expert_types_executed": 1,
            "expert_estimator_forwards_per_query_call": args.n_estimators,
            "router_calls_per_query_call": 0,
        }
    if method == "TabCon":
        return {
            "tabpfn_estimator_forwards_per_query_call": args.n_estimators,
            "expert_types_executed": 2,
            "expert_estimator_forwards_per_query_call": 2 * args.n_estimators,
            "router_calls_per_query_call": 1,
        }
    if method == "Bootstrap":
        return {
            "tabpfn_estimator_forwards_per_query_call": args.bootstrap_repeats
            * args.n_estimators,
            "tabpfn_estimators_per_refit": args.n_estimators,
            "expert_types_executed": 0,
            "expert_estimator_forwards_per_query_call": 0,
            "router_calls_per_query_call": 0,
            "bootstrap_refits_per_new_task": args.bootstrap_repeats,
        }
    if method == "AMP":
        return {
            "tabpfn_estimator_forwards_per_query_call": args.n_estimators,
            "expert_types_executed": 0,
            "expert_estimator_forwards_per_query_call": 0,
            "router_calls_per_query_call": 0,
            "criterion_icdf_grid_calls": args.amp_grid_size,
            "amp_chains": args.amp_b,
            "amp_forward_updates": args.amp_n,
        }
    raise ValueError(method)


def run_worker(args: argparse.Namespace) -> Path:
    if args.method not in METHODS:
        raise ValueError("A worker needs one concrete method.")
    if args.repetitions < 1:
        raise ValueError("repetitions must be positive")
    if args.warmup_repetitions < 1:
        raise ValueError("warmup repetitions must be positive")
    registry = read_json(args.selected_systems)
    if args.method in NEURAL_METHODS and FINAL_REGISTRY_NAME not in registry.get(
        "systems", {}
    ):
        raise KeyError(f"Missing {FINAL_REGISTRY_NAME!r} in selected systems.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"runtime_{method_slug(args.method)}.json"
    partial_output = output.with_suffix(".partial.json")
    if output.exists():
        return output
    started = time.perf_counter()
    model = build_evaluator(
        args.method,
        registry=registry,
        device=args.device,
        n_estimators=args.n_estimators,
        seed=args.seed,
    )
    model_init_seconds = time.perf_counter() - started
    levels = quantile_levels(args.coverages)
    bootstrap_state = {"loaded": False}
    checkpoint_reuse_state = {"loaded": False}
    warmup_args = argparse.Namespace(**vars(args))
    if args.method == "Bootstrap":
        warmup_args.bootstrap_repeats = 1
    if args.method == "AMP":
        warmup_args.amp_b = min(args.amp_b, 4)
        warmup_args.amp_n = min(args.amp_n, 4)
        warmup_args.amp_grid_size = min(args.amp_grid_size, 32)
    rows: list[dict[str, Any]] = []
    if partial_output.exists():
        partial_payload = read_json(partial_output)
        if partial_payload.get("method") != args.method:
            raise ValueError(f"Mismatched partial result at {partial_output}.")
        rows = list(partial_payload.get("rows", []))
    completed = {
        (int(row["context_count"]), int(row["query_count"]), int(row["repetition"]))
        for row in rows
    }
    warmup_seconds = 0.0
    parameters = {
        "context_sizes": list(args.context_sizes),
        "query_sizes": list(args.query_sizes),
        "feature_count": args.feature_count,
        "repetitions": args.repetitions,
        "warmup_repetitions": args.warmup_repetitions,
        "n_estimators": args.n_estimators,
        "bootstrap_repeats": args.bootstrap_repeats,
        "coverages": list(args.coverages),
        "amp_B": args.amp_b,
        "amp_N": args.amp_n,
        "amp_rho": args.amp_rho,
        "amp_grid_size": args.amp_grid_size,
        "generator_family": "rff",
        "query_shift_probability": 0.0,
        "timing_scope": "new-task end-to-end latency after one-time checkpoint loading; neural-method warm-query latency is reported separately",
        "checkpoint_cache_policy": "all TabPFN-based methods reuse loaded RegressorModelSpecs after an unmeasured warmup",
        "task_generation_timed": False,
    }
    provenance = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "selected_systems_sha256": sha256_file(args.selected_systems.resolve()),
    }

    def checkpoint() -> None:
        max_rss_raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        max_rss_mb = (
            max_rss_raw / 1024.0
            if sys.platform != "darwin"
            else max_rss_raw / 1024.0**2
        )
        gpu = None
        if args.device.startswith("cuda") and torch.cuda.is_available():
            gpu = {
                "name": torch.cuda.get_device_name(),
                "total_memory_mb": float(
                    torch.cuda.get_device_properties(
                        torch.cuda.current_device()
                    ).total_memory
                    / 1024**2
                ),
            }
        write_json(
            partial_output,
            {
                "method": args.method,
                "seed": args.seed,
                "model_init_seconds": float(model_init_seconds),
                "warmup_seconds": float(warmup_seconds),
                "max_rss_mb": float(max_rss_mb),
                "gpu": gpu,
                "provenance": provenance,
                "parameters": parameters,
                "operation_counts": operation_counts(args.method, args),
                "rows": rows,
            },
        )

    for context_size in args.context_sizes:
        for query_size in args.query_sizes:
            generator_seed = (
                args.seed + 10000019 * int(context_size) + 100003 * int(query_size)
            )
            generator = PFNEpisodeGenerator(
                base_seed=generator_seed,
                n_context_choices=(int(context_size),),
                n_query=int(query_size),
                n_feature_choices=(int(args.feature_count),),
                families=("rff",),
                query_shift_probability=0.0,
            )
            grid_has_missing_rows = any(
                (
                    (int(context_size), int(query_size), repetition) not in completed
                    for repetition in range(args.repetitions)
                )
            )
            if grid_has_missing_rows:
                warmup_started = time.perf_counter()
                for warmup_repetition in range(args.warmup_repetitions):
                    warmup_episode = generator.sample(10000 + warmup_repetition)
                    warmup_row = measure_episode(
                        args.method,
                        model,
                        warmup_episode.batch,
                        levels,
                        episode_seed=warmup_episode.seed,
                        args=warmup_args,
                        bootstrap_state=bootstrap_state,
                        checkpoint_reuse_state=checkpoint_reuse_state,
                    )
                    if not warmup_row["finite"]:
                        raise RuntimeError(
                            f"Warmup produced non-finite values for context={context_size}, query={query_size}."
                        )
                warmup_seconds += time.perf_counter() - warmup_started
            for repetition in range(args.repetitions):
                key = (int(context_size), int(query_size), int(repetition))
                if key in completed:
                    continue
                episode = generator.sample(repetition + 1)
                row = measure_episode(
                    args.method,
                    model,
                    episode.batch,
                    levels,
                    episode_seed=episode.seed,
                    args=args,
                    bootstrap_state=bootstrap_state,
                    checkpoint_reuse_state=checkpoint_reuse_state,
                )
                row.update(
                    {
                        "repetition": int(repetition),
                        "episode_seed": int(episode.seed),
                        "source_family": str(episode.config.family),
                        "proposal_stratum": str(episode.config.noise),
                    }
                )
                if not row["finite"]:
                    raise RuntimeError(
                        f"Non-finite result for {args.method}, context={context_size}, query={query_size}, repetition={repetition}."
                    )
                rows.append(row)
                completed.add(key)
                checkpoint()
                print(
                    json.dumps(
                        {
                            "method": args.method,
                            "context_size": context_size,
                            "query_size": query_size,
                            "repetition": repetition,
                            "new_task_seconds": row["new_task_seconds"],
                            "warm_query_seconds": row["warm_query_seconds"],
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    checkpoint()
    partial_output.replace(output)
    return output


def worker_command(args: argparse.Namespace, method: str) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--method",
        method,
        "--output-dir",
        str(args.output_dir),
        "--selected-systems",
        str(args.selected_systems),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--context-sizes",
        *[str(value) for value in args.context_sizes],
        "--query-sizes",
        *[str(value) for value in args.query_sizes],
        "--feature-count",
        str(args.feature_count),
        "--repetitions",
        str(args.repetitions),
        "--warmup-repetitions",
        str(args.warmup_repetitions),
        "--n-estimators",
        str(args.n_estimators),
        "--bootstrap-repeats",
        str(args.bootstrap_repeats),
        "--coverages",
        *[str(value) for value in args.coverages],
        "--amp-b",
        str(args.amp_b),
        "--amp-n",
        str(args.amp_n),
        "--amp-rho",
        str(args.amp_rho),
        "--amp-grid-size",
        str(args.amp_grid_size),
    ]
    return command


def flatten_rows(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for payload in payloads:
        for row in payload["rows"]:
            flat = {
                key: value
                for key, value in row.items()
                if key not in {"router_weights", "executed_experts"}
            }
            flat["router_weights"] = json.dumps(row.get("router_weights"))
            flat["executed_experts"] = json.dumps(row.get("executed_experts"))
            flat["model_init_seconds"] = payload["model_init_seconds"]
            flat["warmup_seconds"] = payload["warmup_seconds"]
            flat["max_rss_mb"] = payload["max_rss_mb"]
            rows.append(flat)
    return rows


def summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    groups = sorted(
        {
            (str(row["method"]), int(row["context_count"]), int(row["query_count"]))
            for row in rows
        }
    )
    for method, context_count, query_count in groups:
        selected = [
            row
            for row in rows
            if row["method"] == method
            and int(row["context_count"]) == context_count
            and (int(row["query_count"]) == query_count)
        ]
        record: dict[str, Any] = {
            "method": method,
            "context_count": context_count,
            "query_count": query_count,
            "repetitions": len(selected),
        }
        for metric in ("new_task_seconds", "warm_query_seconds"):
            values = np.asarray(
                [float(row[metric]) for row in selected], dtype=np.float64
            )
            values = values[np.isfinite(values)]
            prefix = metric.removesuffix("_seconds")
            record[f"{prefix}_count"] = int(values.size)
            if values.size:
                record.update(
                    {
                        f"{prefix}_mean_seconds": float(np.mean(values)),
                        f"{prefix}_std_seconds": float(np.std(values, ddof=1))
                        if values.size > 1
                        else 0.0,
                        f"{prefix}_median_seconds": float(np.median(values)),
                        f"{prefix}_q25_seconds": float(np.quantile(values, 0.25)),
                        f"{prefix}_q75_seconds": float(np.quantile(values, 0.75)),
                        f"{prefix}_p90_seconds": float(np.quantile(values, 0.9)),
                        f"{prefix}_p95_seconds": float(np.quantile(values, 0.95)),
                        f"{prefix}_min_seconds": float(np.min(values)),
                        f"{prefix}_max_seconds": float(np.max(values)),
                    }
                )
        summary.append(record)
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_parent_outputs(
    args: argparse.Namespace, payloads: list[dict[str, Any]]
) -> Path:
    combined = {
        "methods": [payload["method"] for payload in payloads],
        "parameters": {
            "seed": args.seed,
            "context_sizes": list(args.context_sizes),
            "query_sizes": list(args.query_sizes),
            "feature_count": args.feature_count,
            "repetitions": args.repetitions,
            "warmup_repetitions": args.warmup_repetitions,
            "n_estimators": args.n_estimators,
            "bootstrap_repeats": args.bootstrap_repeats,
            "coverages": list(args.coverages),
            "amp_B": args.amp_b,
            "amp_N": args.amp_n,
            "amp_rho": args.amp_rho,
            "amp_grid_size": args.amp_grid_size,
            "timing_scope": "new-task end-to-end after one-time model/checkpoint loading",
        },
        "workers": payloads,
    }
    output = args.output_dir / "runtime_all.json"
    write_json(output, combined)
    rows = flatten_rows(payloads)
    write_csv(args.output_dir / "runtime_raw.csv", rows)
    summary = summarize_rows(rows)
    write_json(args.output_dir / "runtime_summary.json", summary)
    write_csv(args.output_dir / "runtime_summary.csv", summary)
    return output


def run_parent(args: argparse.Namespace) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected_methods = METHODS if args.method == "all" else (args.method,)
    payloads: list[dict[str, Any]] = []
    for method in selected_methods:
        print(f"[runtime] starting {method}", flush=True)
        subprocess.run(worker_command(args, method), check=True)
        payload = read_json(args.output_dir / f"runtime_{method_slug(method)}.json")
        payloads.append(payload)
        print(f"[runtime] completed {method}", flush=True)
        write_parent_outputs(args, payloads)
    return write_parent_outputs(args, payloads)


def main() -> None:
    args = parse_args()
    os.environ.setdefault("PYTHONHASHSEED", str(args.seed))
    output = run_worker(args) if args.worker else run_parent(args)
    print(output, flush=True)


if __name__ == "__main__":
    main()
