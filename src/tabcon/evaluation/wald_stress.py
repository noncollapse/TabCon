from __future__ import annotations
import argparse
import traceback
from pathlib import Path
from typing import Any
from tabcon.data.scm_generator import make_stress_generator
from tabcon.data.stress import STRESSES
from tabcon.baselines.wald import (
    COVERAGES,
    METHODS,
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
    parser.add_argument("--episodes-per-stress", type=int, default=128)
    parser.add_argument("--seed", type=int, default=770001)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--coverages", type=float, nargs="+", default=list(COVERAGES))
    parser.add_argument("--rff-features", type=int, default=64)
    parser.add_argument("--min-residual-df", type=int, default=8)
    return parser.parse_args()


def row_from_metrics(
    *,
    stress: str,
    episode: int,
    episode_seed: int,
    batch: Any,
    system: str,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "suite": stress,
        "episode": episode,
        "episode_seed": episode_seed,
        "n_context": len(batch.y_context_noisy_raw),
        "n_query": len(batch.f_query_oracle_raw),
        "n_features": int(batch.X_query_raw.shape[1]),
        "system": system,
        **{key: value for key, value in metrics.items() if not key.startswith("_")},
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_status(args.output_dir, "wald_stress", "running", completed_groups=0)
    rows: list[dict[str, Any]] = []
    total_groups = len(STRESSES) * args.episodes_per_stress
    completed = 0
    try:
        for stress in STRESSES:
            generator = make_stress_generator(base_seed=args.seed, stress=stress)
            for episode in range(args.episodes_per_stress):
                generated = generator.sample(episode)
                results, _ = evaluate_batch(
                    generated.batch,
                    seed=stable_seed("stress", stress, generated.seed),
                    methods=args.methods,
                    coverages=args.coverages,
                    rff_features=args.rff_features,
                    min_residual_df=args.min_residual_df,
                )
                for method, metrics in results.items():
                    rows.append(
                        row_from_metrics(
                            stress=stress,
                            episode=episode,
                            episode_seed=generated.seed,
                            batch=generated.batch,
                            system=method,
                            metrics=metrics,
                        )
                    )
                completed += 1
                if completed % 32 == 0 or completed == total_groups:
                    write_csv_rows(args.output_dir / "raw_metrics.partial.csv", rows)
                    write_status(
                        args.output_dir,
                        "wald_stress",
                        "running",
                        completed_groups=completed,
                        total_groups=total_groups,
                        current_stress=stress,
                        current_episode=episode,
                        rows=len(rows),
                    )
        write_block_outputs(
            args.output_dir,
            block="wald_stress",
            rows=rows,
            key_fields=("suite", "episode"),
            group_fields=("suite",),
            run_config={
                "episodes_per_stress": args.episodes_per_stress,
                "seed": args.seed,
                "stresses": list(STRESSES),
                "methods": list(args.methods),
                "coverages": list(args.coverages),
                "rff_features": args.rff_features,
                "min_residual_df": args.min_residual_df,
                "ci_target": "latent_conditional_mean_f",
                "observation_noise_added_to_interval": False,
            },
            methods=args.methods,
        )
    except BaseException as exc:
        write_json(
            args.output_dir / "failure.json",
            {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "completed_groups": completed,
                "total_groups": total_groups,
                "rows": len(rows),
            },
        )
        write_status(
            args.output_dir,
            "wald_stress",
            "failed",
            completed_groups=completed,
            total_groups=total_groups,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise


if __name__ == "__main__":
    main()
