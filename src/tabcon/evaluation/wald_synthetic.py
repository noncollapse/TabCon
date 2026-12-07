from __future__ import annotations
import argparse
import math
import traceback
from pathlib import Path
from typing import Any
import numpy as np
from tabcon.models.epihead import EpiRegressorBatch
from tabcon.data.pfn_episode_generator import PFNEpisodeGenerator
from tabcon.data.scm_generator import SCMGenerator
from tabcon.metrics import central_interval_score
from tabcon.baselines.wald import (
    COVERAGES,
    METHODS,
    ensure_finite_rows,
    evaluate_batch,
    stable_seed,
    write_block_outputs,
    write_csv_rows,
    write_json,
    write_status,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--conditional-mechanisms", type=int, default=32)
    parser.add_argument("--conditional-queries", type=int, default=16)
    parser.add_argument("--conditional-contexts", type=int, default=64)
    parser.add_argument("--conditional-pool-context", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=880001)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--coverages", type=float, nargs="+", default=list(COVERAGES))
    parser.add_argument("--rff-features", type=int, default=64)
    parser.add_argument("--min-residual-df", type=int, default=8)
    parser.add_argument(
        "--run-marginal", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--run-conditional", action=argparse.BooleanOptionalAction, default=True
    )
    return parser.parse_args()


def row_from_metrics(
    *, metadata: dict[str, Any], system: str, metrics: dict[str, Any]
) -> dict[str, Any]:
    return {
        **metadata,
        "system": system,
        **{key: value for key, value in metrics.items() if not key.startswith("_")},
    }


def run_marginal(args: argparse.Namespace) -> None:
    output_dir = args.output_dir / "marginal_over_x"
    write_status(output_dir, "wald_synthetic_marginal", "running", completed_groups=0)
    generators = [
        (
            "in_prior",
            SCMGenerator(base_seed=args.seed, real_x_probability=0.0),
        ),
        (
            "heldout_function",
            PFNEpisodeGenerator(
                base_seed=args.seed + 100000,
                n_context_choices=(32, 64, 128, 256),
                n_query=64,
                n_feature_choices=(4, 8, 16, 32),
                families=("rff", "mlp", "gp"),
                query_shift_probability=0.0,
            ),
        ),
    ]
    rows: list[dict[str, Any]] = []
    total_groups = len(generators) * args.episodes
    completed = 0
    for suite, generator in generators:
        for episode in range(args.episodes):
            generated = generator.sample(episode)
            results, _ = evaluate_batch(
                generated.batch,
                seed=stable_seed("synthetic_marginal", suite, generated.seed),
                methods=args.methods,
                coverages=args.coverages,
                rff_features=args.rff_features,
                min_residual_df=args.min_residual_df,
            )
            metadata = {
                "suite": suite,
                "episode": episode,
                "episode_seed": generated.seed,
                "n_context": len(generated.batch.y_context_noisy_raw),
                "n_query": len(generated.batch.f_query_oracle_raw),
                "n_features": int(generated.batch.X_query_raw.shape[1]),
            }
            for method, metrics in results.items():
                rows.append(
                    row_from_metrics(metadata=metadata, system=method, metrics=metrics)
                )
            completed += 1
            if completed % 16 == 0 or completed == total_groups:
                write_csv_rows(output_dir / "raw_metrics.partial.csv", rows)
                write_status(
                    output_dir,
                    "wald_synthetic_marginal",
                    "running",
                    completed_groups=completed,
                    total_groups=total_groups,
                    current_suite=suite,
                    current_episode=episode,
                    rows=len(rows),
                )
    write_block_outputs(
        output_dir,
        block="wald_synthetic_marginal",
        rows=rows,
        key_fields=("suite", "episode"),
        group_fields=("suite",),
        run_config={
            "episodes": args.episodes,
            "seed": args.seed,
            "heldout_query_shift_probability": 0.0,
            "methods": list(args.methods),
            "coverages": list(args.coverages),
            "rff_features": args.rff_features,
            "min_residual_df": args.min_residual_df,
            "ci_target": "latent_conditional_mean_f",
            "observation_noise_added_to_interval": False,
        },
        methods=args.methods,
    )


def sampled_context_batch(
    source_batch: EpiRegressorBatch,
    *,
    query_index: slice,
    context_size: int,
    rng: np.random.Generator,
) -> EpiRegressorBatch:
    n_context = len(source_batch.y_context_noisy_raw)
    indices = np.sort(
        rng.choice(n_context, size=min(context_size, n_context), replace=False)
    )
    return EpiRegressorBatch(
        X_context_raw=source_batch.X_context_raw.iloc[indices]
        if hasattr(source_batch.X_context_raw, "iloc")
        else source_batch.X_context_raw[indices],
        y_context_noisy_raw=source_batch.y_context_noisy_raw[indices],
        X_query_raw=source_batch.X_query_raw.iloc[query_index]
        if hasattr(source_batch.X_query_raw, "iloc")
        else source_batch.X_query_raw[query_index],
        f_query_oracle_raw=source_batch.f_query_oracle_raw[query_index],
    )


def conditional_generators(args: argparse.Namespace) -> list[tuple[str, Any]]:
    return [
        (
            "in_prior_conditional_x",
            SCMGenerator(
                base_seed=args.seed + 700000,
                real_x_probability=0.0,
                context_min=args.conditional_pool_context,
                context_max=args.conditional_pool_context,
                query_choices=(args.conditional_queries,),
            ),
        ),
        (
            "heldout_function_conditional_x",
            PFNEpisodeGenerator(
                base_seed=args.seed + 800000,
                n_context_choices=(args.conditional_pool_context,),
                n_query=args.conditional_queries,
                n_feature_choices=(4, 8, 16, 32),
                families=("rff", "mlp", "gp"),
                query_shift_probability=0.0,
            ),
        ),
    ]


def run_conditional(args: argparse.Namespace) -> None:
    output_dir = args.output_dir / "conditional_on_x"
    write_status(output_dir, "wald_synthetic_conditional_on_x", "running")
    context_choices = np.asarray([32, 64, 128, 256], dtype=int)
    rows: list[dict[str, Any]] = []
    per_x_hits: dict[tuple[str, int, int, str], dict[int, list[float]]] = {}
    per_x_lengths: dict[tuple[str, int, int, str], dict[int, list[float]]] = {}
    per_x_scores: dict[tuple[str, int, int, str], dict[int, list[float]]] = {}
    generators = conditional_generators(args)
    total_groups = (
        len(generators) * args.conditional_mechanisms * args.conditional_contexts
    )
    completed = 0
    for suite, generator in generators:
        for mechanism in range(args.conditional_mechanisms):
            generated = generator.sample(mechanism)
            for context_repeat in range(args.conditional_contexts):
                rng = np.random.default_rng(generated.seed + 9000000 + context_repeat)
                context_size = int(rng.choice(context_choices))
                batch = sampled_context_batch(
                    generated.batch,
                    query_index=slice(0, args.conditional_queries),
                    context_size=context_size,
                    rng=rng,
                )
                results, _ = evaluate_batch(
                    batch,
                    seed=stable_seed(
                        "synthetic_conditional", suite, generated.seed, context_repeat
                    ),
                    methods=args.methods,
                    coverages=args.coverages,
                    rff_features=args.rff_features,
                    min_residual_df=args.min_residual_df,
                )
                target = np.asarray(batch.f_query_oracle_raw)
                metadata = {
                    "suite": suite,
                    "mechanism": mechanism,
                    "context_repeat": context_repeat,
                    "episode_seed": generated.seed,
                    "context_size": context_size,
                    "n_context": len(batch.y_context_noisy_raw),
                    "n_query": len(target),
                    "n_features": int(batch.X_query_raw.shape[1]),
                }
                for method, metrics in results.items():
                    rows.append(
                        row_from_metrics(
                            metadata=metadata, system=method, metrics=metrics
                        )
                    )
                    quantiles = metrics["_quantiles"]
                    for query_index in range(args.conditional_queries):
                        key = (suite, mechanism, query_index, method)
                        per_x_hits.setdefault(
                            key, {int(round(c * 100)): [] for c in args.coverages}
                        )
                        per_x_lengths.setdefault(
                            key, {int(round(c * 100)): [] for c in args.coverages}
                        )
                        per_x_scores.setdefault(
                            key, {int(round(c * 100)): [] for c in args.coverages}
                        )
                        for coverage in args.coverages:
                            alpha = 1.0 - coverage
                            suffix = int(round(coverage * 100))
                            lower = float(quantiles[alpha / 2.0][query_index])
                            upper = float(quantiles[1.0 - alpha / 2.0][query_index])
                            truth = float(target[query_index])
                            per_x_hits[key][suffix].append(
                                float(lower <= truth <= upper)
                            )
                            per_x_lengths[key][suffix].append(upper - lower)
                            per_x_scores[key][suffix].append(
                                central_interval_score(
                                    np.asarray([lower]),
                                    np.asarray([upper]),
                                    np.asarray([truth]),
                                    coverage,
                                )
                            )
                completed += 1
                if completed % 64 == 0 or completed == total_groups:
                    write_csv_rows(output_dir / "raw_metrics.partial.csv", rows)
                    write_status(
                        output_dir,
                        "wald_synthetic_conditional_on_x",
                        "running",
                        completed_groups=completed,
                        total_groups=total_groups,
                        current_suite=suite,
                        current_mechanism=mechanism,
                        current_context_repeat=context_repeat,
                        rows=len(rows),
                    )
    per_x_rows: list[dict[str, Any]] = []
    for key, hits in per_x_hits.items():
        suite, mechanism, query_index, method = key
        row: dict[str, Any] = {
            "suite": suite,
            "mechanism": mechanism,
            "query_index": query_index,
            "system": method,
        }
        for coverage in args.coverages:
            suffix = int(round(coverage * 100))
            row[f"conditional_coverage_{suffix}"] = float(np.mean(hits[suffix]))
            row[f"conditional_abs_cov_error_{suffix}"] = abs(
                row[f"conditional_coverage_{suffix}"] - coverage
            )
            row[f"mean_length_{suffix}"] = float(np.mean(per_x_lengths[key][suffix]))
            row[f"mean_interval_score_{suffix}"] = float(
                np.mean(per_x_scores[key][suffix])
            )
        per_x_rows.append(row)
    ensure_finite_rows(per_x_rows)
    write_csv_rows(output_dir / "per_x_metrics.csv", per_x_rows)
    summary = summarize_per_x(per_x_rows, args.coverages)
    write_json(output_dir / "per_x_summary.json", summary)
    write_block_outputs(
        output_dir,
        block="wald_synthetic_conditional_on_x",
        rows=rows,
        key_fields=("suite", "mechanism", "context_repeat"),
        group_fields=("suite",),
        run_config={
            "mechanisms": args.conditional_mechanisms,
            "queries_per_mechanism": args.conditional_queries,
            "contexts_per_query": args.conditional_contexts,
            "conditional_pool_context": args.conditional_pool_context,
            "context_choices": [32, 64, 128, 256],
            "heldout_query_shift_probability": 0.0,
            "seed": args.seed,
            "methods": list(args.methods),
            "coverages": list(args.coverages),
            "rff_features": args.rff_features,
            "min_residual_df": args.min_residual_df,
            "ci_target": "latent_conditional_mean_f",
            "observation_noise_added_to_interval": False,
        },
        methods=args.methods,
    )


def summarize_per_x(
    rows: list[dict[str, Any]], coverages: list[float] | tuple[float, ...]
) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        grouped.setdefault(str(row["suite"]), {}).setdefault(
            str(row["system"]), []
        ).append(row)
    for suite, by_method in grouped.items():
        summary[suite] = {}
        for method, selected in by_method.items():
            values_out: dict[str, float] = {}
            for coverage in coverages:
                suffix = int(round(coverage * 100))
                values = np.asarray(
                    [row[f"conditional_coverage_{suffix}"] for row in selected]
                )
                tail_size = max(1, int(math.ceil(0.2 * len(values))))
                values_out[f"conditional_coverage_{suffix}_mean"] = float(
                    np.mean(values)
                )
                values_out[f"conditional_coverage_{suffix}_median"] = float(
                    np.median(values)
                )
                values_out[f"conditional_coverage_{suffix}_worst20_mean"] = float(
                    np.mean(np.sort(values)[:tail_size])
                )
                deficits = np.maximum(coverage - values, 0.0)
                values_out[f"conditional_deficit_{suffix}_cvar80"] = float(
                    np.mean(np.sort(deficits)[-tail_size:])
                )
            summary[suite][method] = values_out
    return summary


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.run_marginal and (not args.run_conditional):
        raise ValueError("At least one synthetic section must be enabled.")
    try:
        if args.run_marginal:
            run_marginal(args)
        if args.run_conditional:
            run_conditional(args)
    except BaseException as exc:
        write_json(
            args.output_dir / "failure.json",
            {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
        raise


if __name__ == "__main__":
    main()
