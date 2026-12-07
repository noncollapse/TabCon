"""Shared-executor microbenchmark for Native, Global, and TabCon.

The benchmark fits one TabPFN context and executes the frozen backbone exactly
once per task. Native, Global, and TabCon then consume the same cached executor
outputs. This isolates method-specific postprocessing from public API wrappers.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
import platform
import socket
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence
import numpy as np
import torch
from tabcon.data.pfn_episode_generator import PFNEpisodeGenerator
from tabcon.models.residual import FrozenEpisode, ensemble_logits, head_estimator_logits
from tabcon.evaluation.common import (
    COVERAGES,
    TabConPredictor,
    SystemSpec,
    quantile_levels,
)
from tabcon.models.distributions import native_probs_in_residual_coordinate
from tabcon.models.backbone import reuse_loaded_model_specs
from tabcon.models.epihead import EpiEstimatorOutput, iter_aligned_embeddings

FINAL_REGISTRY_NAME = "TabCon"
METHODS = ("Native", "Global", "TabCon")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--selected-systems", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--context-sizes", type=int, nargs="+", default=[64, 128, 256, 512, 1024]
    )
    parser.add_argument("--query-sizes", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--feature-count", type=int, default=16)
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--postprocess-repeats", type=int, default=10)
    parser.add_argument("--warmup-repeats", type=int, default=3)
    parser.add_argument("--n-estimators", type=int, default=8)
    parser.add_argument("--coverages", type=float, nargs="+", default=list(COVERAGES))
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


def synchronize(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def timed(function: Callable[[], Any], device: str) -> tuple[Any, float]:
    synchronize(device)
    started = time.perf_counter()
    value = function()
    synchronize(device)
    return (value, float(time.perf_counter() - started))


def build_evaluator(
    registry: dict[str, Any], *, device: str, n_estimators: int, seed: int
) -> TabConPredictor:
    final = registry["systems"][FINAL_REGISTRY_NAME]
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


def native_quantiles_from_outputs(
    evaluator: TabConPredictor,
    outputs: Sequence[EpiEstimatorOutput],
    levels: Sequence[float],
) -> dict[float, np.ndarray]:
    model = evaluator.model
    base = model.base_regressor
    accumulated: torch.Tensor | None = None
    count = 0
    for output in outputs:
        probabilities = model._native_probs_for_output(output)
        contribution = (
            probabilities.clamp_min(1e-12).log()
            if base.average_before_softmax
            else probabilities
        )
        accumulated = (
            contribution if accumulated is None else accumulated + contribution
        )
        count += 1
    if accumulated is None or count == 0:
        raise RuntimeError("Native postprocessing received no estimator outputs.")
    probabilities = (
        (accumulated / count).softmax(dim=-1)
        if base.average_before_softmax
        else accumulated / count
    )
    logits = probabilities.clamp_min(1e-12).log()
    return {
        float(level): base.raw_space_bardist_.icdf(logits, float(level))
        .detach()
        .cpu()
        .numpy()
        for level in levels
    }


def global_quantiles_from_outputs(
    evaluator: TabConPredictor,
    outputs: Sequence[EpiEstimatorOutput],
    levels: Sequence[float],
) -> dict[float, np.ndarray]:
    model = evaluator.model
    base = model.base_regressor
    head_probabilities: list[torch.Tensor] = []
    native_accumulated: torch.Tensor | None = None
    count = 0
    parameter = next(evaluator.source_head.parameters())
    for output in outputs:
        embedding = output.embedding.to(device=parameter.device, dtype=parameter.dtype)
        head_probabilities.append(evaluator.source_head(embedding).softmax(dim=-1))
        native_probabilities = model._native_probs_for_output(output)
        native_contribution = (
            native_probabilities.clamp_min(1e-12).log()
            if base.average_before_softmax
            else native_probabilities
        )
        native_accumulated = (
            native_contribution
            if native_accumulated is None
            else native_accumulated + native_contribution
        )
        count += 1
    if not head_probabilities or native_accumulated is None or count == 0:
        raise RuntimeError("Global postprocessing received no estimator outputs.")
    native_probabilities = (
        (native_accumulated / count).softmax(dim=-1)
        if base.average_before_softmax
        else native_accumulated / count
    )
    native_logits = native_probabilities.clamp_min(1e-12).log()
    native_mean = base.raw_space_bardist_.mean(native_logits)
    global_logits = (
        torch.stack(head_probabilities, dim=0).mean(dim=0).clamp_min(1e-12).log()
    )
    criterion = base.znorm_space_bardist_
    raw_scale = float(model.residual_raw_scale())
    return {
        float(level): (
            native_mean + raw_scale * criterion.icdf(global_logits, float(level))
        )
        .detach()
        .cpu()
        .numpy()
        for level in levels
    }


def tabcon_quantiles_from_outputs(
    evaluator: TabConPredictor,
    batch: Any,
    outputs: Sequence[EpiEstimatorOutput],
    levels: Sequence[float],
) -> tuple[dict[float, np.ndarray], tuple[str, ...], tuple[float, ...]]:
    model = evaluator.model
    criterion = model.base_regressor.znorm_space_bardist_
    native_log_probs, native_mean = native_probs_in_residual_coordinate(model, outputs)
    embeddings = tuple((output.embedding.detach().float() for output in outputs))
    frozen = FrozenEpisode(
        embeddings=embeddings,
        native_log_probs=native_log_probs,
        native_mean_raw=native_mean.detach().float(),
        target_residual=torch.zeros_like(native_mean, dtype=torch.float32),
        raw_scale=float(model.residual_raw_scale()),
        n_context=int(batch.X_context_raw.shape[0]),
        n_features=int(batch.X_context_raw.shape[1]),
    )
    route = evaluator.router(embeddings=torch.stack(embeddings, dim=0))
    active_indices = tuple(
        (
            int(index)
            for index in torch.nonzero(route["weights"] > 0, as_tuple=False)
            .flatten()
            .tolist()
        )
    )
    expected_active = min(
        int(getattr(evaluator.router, "top_k", len(evaluator._router_expert_names))),
        len(evaluator._router_expert_names),
    )
    if len(active_indices) != expected_active:
        raise RuntimeError(
            f"TabCon activated {len(active_indices)} experts; expected {expected_active}."
        )
    head_by_name = {
        "source": evaluator.source_head,
        "shrink": evaluator.shrink_head,
        "expand": evaluator.expand_head,
    }
    names = evaluator._router_expert_names
    selected_logits = {
        index: ensemble_logits(
            head_estimator_logits(head_by_name[names[index]], frozen)
        )
        .detach()
        .float()
        for index in active_indices
    }
    mixed_probability = sum(
        (
            route["weights"][index] * selected_logits[index].softmax(dim=-1)
            for index in active_indices
        )
    )
    mixed_logits = mixed_probability.clamp_min(1e-12).log()
    raw_scale = float(model.residual_raw_scale())
    quantiles = {
        float(level): (
            native_mean + raw_scale * criterion.icdf(mixed_logits, float(level))
        )
        .detach()
        .cpu()
        .numpy()
        for level in levels
    }
    weights = tuple(
        (float(value) for value in route["weights"].detach().cpu().tolist())
    )
    active_names = tuple((names[index] for index in active_indices))
    return (quantiles, active_names, weights)


def finite_quantiles(values: dict[float, np.ndarray]) -> bool:
    return bool(values) and all((np.isfinite(value).all() for value in values.values()))


def median_timed(
    function: Callable[[], Any], *, repeats: int, device: str
) -> tuple[Any, float]:
    values: list[float] = []
    result: Any = None
    for _ in range(repeats):
        result, seconds = timed(function, device)
        values.append(seconds)
    return (result, float(statistics.median(values)))


def write_raw_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for context_count in sorted({int(row["context_count"]) for row in rows}):
        for query_count in sorted({int(row["query_count"]) for row in rows}):
            group = [
                row
                for row in rows
                if int(row["context_count"]) == context_count
                and int(row["query_count"]) == query_count
            ]
            executor = [float(row["executor_seconds"]) for row in group]
            for method in METHODS:
                post = [float(row[f"{method.lower()}_post_seconds"]) for row in group]
                core = [float(row[f"{method.lower()}_core_seconds"]) for row in group]
                output.append(
                    {
                        "context_count": context_count,
                        "query_count": query_count,
                        "method": method,
                        "repetitions": len(group),
                        "executor_median_seconds": statistics.median(executor),
                        "postprocess_median_seconds": statistics.median(post),
                        "core_median_seconds": statistics.median(core),
                        "core_q25_seconds": np.quantile(core, 0.25),
                        "core_q75_seconds": np.quantile(core, 0.75),
                        "incremental_vs_native_median_seconds": statistics.median(
                            (
                                float(row[f"{method.lower()}_post_seconds"])
                                - float(row["native_post_seconds"])
                                for row in group
                            )
                        ),
                    }
                )
    return output


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.repetitions < 1 or args.postprocess_repeats < 1 or args.warmup_repeats < 1:
        raise ValueError("All repetition counts must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    registry = read_json(args.selected_systems)
    evaluator = build_evaluator(
        registry, device=args.device, n_estimators=args.n_estimators, seed=args.seed
    )
    levels = tuple(quantile_levels(args.coverages))
    rows: list[dict[str, Any]] = []
    validated = False
    for context_count in args.context_sizes:
        for query_count in args.query_sizes:
            generator_seed = (
                args.seed + 10000019 * int(context_count) + 100003 * int(query_count)
            )
            generator = PFNEpisodeGenerator(
                base_seed=generator_seed,
                n_context_choices=(int(context_count),),
                n_query=int(query_count),
                n_feature_choices=(int(args.feature_count),),
                families=("rff",),
                query_shift_probability=0.0,
            )
            for warmup_index in range(args.warmup_repeats):
                warmup = generator.sample(10000 + warmup_index).batch
                evaluator._fit_and_load(warmup)
                reuse_loaded_model_specs(evaluator.model.base_regressor)
                outputs = list(
                    iter_aligned_embeddings(
                        evaluator.model.base_regressor, warmup.X_query_raw
                    )
                )
                native_quantiles_from_outputs(evaluator, outputs, levels)
                global_quantiles_from_outputs(evaluator, outputs, levels)
                tabcon_quantiles_from_outputs(evaluator, warmup, outputs, levels)
            for repetition in range(args.repetitions):
                episode = generator.sample(repetition + 1)
                batch = episode.batch
                _, fit_seconds = timed(
                    lambda: evaluator._fit_and_load(batch), args.device
                )
                reuse_loaded_model_specs(evaluator.model.base_regressor)
                outputs, executor_seconds = timed(
                    lambda: list(
                        iter_aligned_embeddings(
                            evaluator.model.base_regressor, batch.X_query_raw
                        )
                    ),
                    args.device,
                )
                functions: dict[str, Callable[[], Any]] = {
                    "Native": lambda: native_quantiles_from_outputs(
                        evaluator, outputs, levels
                    ),
                    "Global": lambda: global_quantiles_from_outputs(
                        evaluator, outputs, levels
                    ),
                    "TabCon": lambda: tabcon_quantiles_from_outputs(
                        evaluator, batch, outputs, levels
                    ),
                }
                method_order = tuple(
                    (
                        METHODS[(index + repetition) % len(METHODS)]
                        for index in range(len(METHODS))
                    )
                )
                results: dict[str, Any] = {}
                post_seconds: dict[str, float] = {}
                for method in method_order:
                    result, seconds = median_timed(
                        functions[method],
                        repeats=args.postprocess_repeats,
                        device=args.device,
                    )
                    results[method] = result
                    post_seconds[method] = seconds
                native_values = results["Native"]
                global_values = results["Global"]
                tabcon_values, active_names, route_weights = results["TabCon"]
                finite = (
                    finite_quantiles(native_values)
                    and finite_quantiles(global_values)
                    and finite_quantiles(tabcon_values)
                )
                if not finite:
                    raise FloatingPointError(
                        "Shared-executor benchmark produced NaN/Inf."
                    )
                if len(active_names) != 2:
                    raise RuntimeError("TabCon did not execute exactly two experts.")
                if not validated and context_count == 256 and (query_count == 256):
                    official_native = evaluator.model.base_regressor.predict(
                        batch.X_query_raw,
                        output_type="quantiles",
                        quantiles=list(levels),
                    )
                    native_difference = max(
                        (
                            float(
                                np.max(
                                    np.abs(
                                        np.asarray(official_value)
                                        - native_values[float(level)]
                                    )
                                )
                            )
                            for level, official_value in zip(
                                levels, official_native, strict=True
                            )
                        )
                    )
                    if native_difference > 1e-06:
                        raise RuntimeError(
                            f"Low-level Native mismatch: max abs diff={native_difference}."
                        )
                    validated = True
                row = {
                    "context_count": int(context_count),
                    "query_count": int(query_count),
                    "feature_count": int(args.feature_count),
                    "repetition": int(repetition),
                    "episode_seed": int(episode.seed),
                    "fit_seconds": fit_seconds,
                    "executor_seconds": executor_seconds,
                    "native_post_seconds": post_seconds["Native"],
                    "global_post_seconds": post_seconds["Global"],
                    "tabcon_post_seconds": post_seconds["TabCon"],
                    "native_core_seconds": executor_seconds + post_seconds["Native"],
                    "global_core_seconds": executor_seconds + post_seconds["Global"],
                    "tabcon_core_seconds": executor_seconds + post_seconds["TabCon"],
                    "tabcon_active_experts": "+".join(active_names),
                    "tabcon_active_count": len(active_names),
                    "tabcon_router_weights": json.dumps(route_weights),
                    "finite": finite,
                }
                rows.append(row)
                print(
                    json.dumps(
                        {
                            "context": context_count,
                            "query": query_count,
                            "repetition": repetition,
                            "executor": executor_seconds,
                            "native_post": post_seconds["Native"],
                            "global_post": post_seconds["Global"],
                            "tabcon_post": post_seconds["TabCon"],
                            "active": active_names,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    raw_path = args.output_dir / "shared_executor_raw.csv"
    summary_path = args.output_dir / "shared_executor_summary.csv"
    write_raw_csv(raw_path, rows)
    summary = summarize(rows)
    write_summary_csv(summary_path, summary)
    final = registry["systems"][FINAL_REGISTRY_NAME]
    metadata = {
        "status": "complete",
        "methods": list(METHODS),
        "bootstrap_included": False,
        "seed": args.seed,
        "context_sizes": args.context_sizes,
        "query_sizes": args.query_sizes,
        "feature_count": args.feature_count,
        "repetitions": args.repetitions,
        "postprocess_repeats": args.postprocess_repeats,
        "warmup_repeats": args.warmup_repeats,
        "n_estimators": args.n_estimators,
        "coverages": args.coverages,
        "native_equivalence_checked": validated,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name()
        if args.device.startswith("cuda") and torch.cuda.is_available()
        else None,
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "selected_systems_sha256": sha256_file(args.selected_systems.resolve()),
        "router_checkpoint": str(final["checkpoint"]),
        "source_checkpoint": str(final["source_checkpoint"]),
        "expert_checkpoint": str(final["expert_checkpoint"]),
        "timing_scope": "one shared low-level TabPFN executor call plus method-specific postprocessing; context fit and public API wrappers excluded",
    }
    write_json(args.output_dir / "metadata.json", metadata)
    print(args.output_dir)


if __name__ == "__main__":
    main()
