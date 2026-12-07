from __future__ import annotations
import argparse
from pathlib import Path
from typing import Any
import numpy as np
from tabcon.models.epihead import EpiRegressorBatch
from tabcon.data.pfn_episode_generator import PFNEpisodeGenerator
from tabcon.data.scm_generator import SCMGenerator
from tabcon.metrics import central_interval_score
from tabcon.evaluation.common import (
    COVERAGES,
    METHODS,
    build_evaluators,
    ensure_no_bad_values,
    evaluate_batch_methods,
    read_json,
    set_telemetry_off,
    write_block_outputs,
    write_csv_rows,
    write_json,
    write_status,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected-systems", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--conditional-mechanisms", type=int, default=32)
    parser.add_argument("--conditional-queries", type=int, default=16)
    parser.add_argument("--conditional-contexts", type=int, default=64)
    parser.add_argument("--conditional-pool-context", type=int, default=1024)
    parser.add_argument("--bootstrap-repeats", type=int, default=30)
    parser.add_argument("--n-estimators", type=int, default=8)
    parser.add_argument("--seed", type=int, default=880001)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--coverages", type=float, nargs="+", default=list(COVERAGES))
    parser.add_argument(
        "--run-marginal", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--run-conditional", action=argparse.BooleanOptionalAction, default=True
    )
    return parser.parse_args()


def row_from_metrics(
    *, suite: str, episode: int, episode_seed: int, system: str, metrics: dict[str, Any]
) -> dict[str, Any]:
    return {
        "suite": suite,
        "episode": episode,
        "episode_seed": episode_seed,
        "system": system,
        **{key: value for key, value in metrics.items() if not key.startswith("_")},
    }


def run_marginal(args: argparse.Namespace, selected: dict[str, Any]) -> None:
    output_dir = args.output_dir / "marginal_over_x"
    write_status(output_dir, "synthetic_main_marginal", "running")
    evaluators = build_evaluators(
        selected,
        device=args.device,
        n_estimators=args.n_estimators,
        seed=args.seed,
        methods=args.methods,
    )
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
    for suite, generator in generators:
        for episode in range(args.episodes):
            generated = generator.sample(episode)
            result = evaluate_batch_methods(
                generated.batch,
                evaluators,
                methods=args.methods,
                device=args.device,
                bootstrap_repeats=args.bootstrap_repeats,
                bootstrap_seed=generated.seed + 500000000,
                bootstrap_n_estimators=args.n_estimators,
                amp_n_estimators=args.n_estimators,
                coverages=args.coverages,
            )
            for system, metrics in result.items():
                rows.append(
                    row_from_metrics(
                        suite=suite,
                        episode=episode,
                        episode_seed=generated.seed,
                        system=system,
                        metrics=metrics,
                    )
                )
    ensure_no_bad_values(rows)
    write_block_outputs(
        output_dir,
        block="synthetic_main_marginal",
        rows=rows,
        key_fields=("suite", "episode"),
        group_fields=("suite",),
        run_config={
            "episodes": args.episodes,
            "seed": args.seed,
            "heldout_query_shift_probability": 0.0,
            "bootstrap_repeats": args.bootstrap_repeats,
            "n_estimators": args.n_estimators,
            "device": args.device,
            "methods": list(args.methods),
            "coverages": list(args.coverages),
        },
        methods=tuple(args.methods),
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


def conditional_source_generators(args: argparse.Namespace) -> list[tuple[str, Any]]:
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


def run_conditional(args: argparse.Namespace, selected: dict[str, Any]) -> None:
    output_dir = args.output_dir / "conditional_on_x"
    write_status(output_dir, "synthetic_main_conditional_on_x", "running")
    evaluators = build_evaluators(
        selected,
        device=args.device,
        n_estimators=args.n_estimators,
        seed=args.seed + 1,
        methods=args.methods,
    )
    context_choices = np.asarray([32, 64, 128, 256], dtype=int)
    per_x_hits: dict[tuple[str, int, int, str], dict[int, list[float]]] = {}
    per_x_lengths: dict[tuple[str, int, int, str], dict[int, list[float]]] = {}
    per_x_scores: dict[tuple[str, int, int, str], dict[int, list[float]]] = {}
    rows: list[dict[str, Any]] = []
    for suite, generator in conditional_source_generators(args):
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
                result = evaluate_batch_methods(
                    batch,
                    evaluators,
                    methods=args.methods,
                    device=args.device,
                    bootstrap_repeats=args.bootstrap_repeats,
                    bootstrap_seed=generated.seed + 600000000 + context_repeat,
                    bootstrap_n_estimators=args.n_estimators,
                    amp_n_estimators=args.n_estimators,
                    include_nll=False,
                    coverages=args.coverages,
                )
                target = np.asarray(batch.f_query_oracle_raw)
                for system, metrics in result.items():
                    center = metrics["_center"]
                    rows.append(
                        {
                            "suite": suite,
                            "mechanism": mechanism,
                            "context_repeat": context_repeat,
                            "episode_seed": generated.seed,
                            "context_size": context_size,
                            "system": system,
                            **{
                                k: v
                                for k, v in metrics.items()
                                if not k.startswith("_")
                            },
                            "median_rmse": float(
                                np.sqrt(np.mean((center - target) ** 2))
                            ),
                        }
                    )
                    quantiles = metrics["_quantiles"]
                    for q_index in range(args.conditional_queries):
                        key = (suite, mechanism, q_index, system)
                        per_x_hits.setdefault(
                            key, {int(c * 100): [] for c in args.coverages}
                        )
                        per_x_lengths.setdefault(
                            key, {int(c * 100): [] for c in args.coverages}
                        )
                        per_x_scores.setdefault(
                            key, {int(c * 100): [] for c in args.coverages}
                        )
                        for coverage in args.coverages:
                            alpha = 1 - coverage
                            suffix = int(round(coverage * 100))
                            lower = float(quantiles[alpha / 2][q_index])
                            upper = float(quantiles[1 - alpha / 2][q_index])
                            truth = float(target[q_index])
                            hit = float(lower <= truth <= upper)
                            per_x_hits[key][suffix].append(hit)
                            per_x_lengths[key][suffix].append(upper - lower)
                            per_x_scores[key][suffix].append(
                                central_interval_score(
                                    np.asarray([lower]),
                                    np.asarray([upper]),
                                    np.asarray([truth]),
                                    coverage,
                                )
                            )
    per_x_rows: list[dict[str, Any]] = []
    for key, hits in per_x_hits.items():
        suite, mechanism, query_index, system = key
        row: dict[str, Any] = {
            "suite": suite,
            "mechanism": mechanism,
            "query_index": query_index,
            "system": system,
        }
        for coverage in args.coverages:
            suffix = int(round(coverage * 100))
            row[f"conditional_coverage_{suffix}"] = float(np.mean(hits[suffix]))
            row[f"conditional_abs_cov_error_{suffix}"] = float(
                abs(row[f"conditional_coverage_{suffix}"] - coverage)
            )
            row[f"mean_length_{suffix}"] = float(np.mean(per_x_lengths[key][suffix]))
            row[f"mean_interval_score_{suffix}"] = float(
                np.mean(per_x_scores[key][suffix])
            )
        per_x_rows.append(row)
    write_csv_rows(output_dir / "per_x_metrics.csv", per_x_rows)
    write_json(
        output_dir / "per_x_summary.json", summarize_per_x(per_x_rows, args.coverages)
    )
    ensure_no_bad_values(rows)
    write_block_outputs(
        output_dir,
        block="synthetic_main_conditional_on_x",
        rows=rows,
        key_fields=("suite", "mechanism", "context_repeat"),
        group_fields=("suite",),
        run_config={
            "mechanisms": args.conditional_mechanisms,
            "queries_per_mechanism": args.conditional_queries,
            "contexts_per_query": args.conditional_contexts,
            "conditional_pool_context": args.conditional_pool_context,
            "heldout_query_shift_probability": 0.0,
            "bootstrap_repeats": args.bootstrap_repeats,
            "n_estimators": args.n_estimators,
            "device": args.device,
            "methods": list(args.methods),
            "coverages": list(args.coverages),
        },
        methods=tuple(args.methods),
    )


def summarize_per_x(
    rows: list[dict[str, Any]], coverages: list[float]
) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in rows:
        grouped.setdefault(str(row["suite"]), {}).setdefault(
            str(row["system"]), []
        ).append(row)
    out: dict[str, Any] = {}
    for suite, by_system in grouped.items():
        out[suite] = {}
        for system, selected in by_system.items():
            out[suite][system] = {}
            for coverage in coverages:
                suffix = int(round(coverage * 100))
                values = np.asarray(
                    [row[f"conditional_coverage_{suffix}"] for row in selected],
                    dtype=float,
                )
                out[suite][system][f"conditional_coverage_{suffix}_mean"] = float(
                    np.mean(values)
                )
                out[suite][system][f"conditional_coverage_{suffix}_median"] = float(
                    np.median(values)
                )
                out[suite][system][f"conditional_coverage_{suffix}_q10"] = float(
                    np.quantile(values, 0.1)
                )
                out[suite][system][f"conditional_coverage_{suffix}_q90"] = float(
                    np.quantile(values, 0.9)
                )
                out[suite][system][f"conditional_coverage_{suffix}_worst10_mean"] = (
                    float(np.mean(np.sort(values)[: max(1, len(values) // 10)]))
                )
                out[suite][system][
                    f"conditional_coverage_{suffix}_frac_below_nominal_minus_0.05"
                ] = float(np.mean(values < coverage - 0.05))
                out[suite][system][
                    f"conditional_coverage_{suffix}_mean_abs_calibration_error"
                ] = float(np.mean(np.abs(values - coverage)))
    return out


def main() -> None:
    args = parse_args()
    set_telemetry_off()
    selected = read_json(args.selected_systems)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.run_marginal and (not args.run_conditional):
        raise ValueError("At least one synthetic section must be enabled.")
    if args.run_marginal:
        run_marginal(args, selected)
    if args.run_conditional:
        run_conditional(args, selected)


if __name__ == "__main__":
    main()
