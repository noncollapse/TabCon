from __future__ import annotations
import argparse
from pathlib import Path
from typing import Any
from tabcon.data.scm_generator import make_stress_generator
from tabcon.data.stress import STRESSES
from tabcon.evaluation.common import (
    COVERAGES,
    METHODS,
    build_evaluators,
    ensure_no_bad_values,
    evaluate_batch_methods,
    read_json,
    set_telemetry_off,
    write_block_outputs,
    write_status,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected-systems", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes-per-stress", type=int, default=128)
    parser.add_argument("--seed", type=int, default=770001)
    parser.add_argument("--bootstrap-repeats", type=int, default=30)
    parser.add_argument("--n-estimators", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--coverages", type=float, nargs="+", default=list(COVERAGES))
    return parser.parse_args()


def row_from_metrics(
    *,
    stress: str,
    episode: int,
    episode_seed: int,
    system: str,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "suite": stress,
        "episode": episode,
        "episode_seed": episode_seed,
        "system": system,
        **{key: value for key, value in metrics.items() if not key.startswith("_")},
    }


def main() -> None:
    args = parse_args()
    set_telemetry_off()
    selected = read_json(args.selected_systems)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_status(args.output_dir, "stress", "running")
    evaluators = build_evaluators(
        selected,
        device=args.device,
        n_estimators=args.n_estimators,
        seed=args.seed,
        methods=args.methods,
    )
    rows: list[dict[str, Any]] = []
    for stress in STRESSES:
        generator = make_stress_generator(base_seed=args.seed, stress=stress)
        for episode in range(args.episodes_per_stress):
            generated = generator.sample(episode)
            result = evaluate_batch_methods(
                generated.batch,
                evaluators,
                methods=args.methods,
                device=args.device,
                bootstrap_repeats=args.bootstrap_repeats,
                bootstrap_seed=generated.seed + 700000000,
                bootstrap_n_estimators=args.n_estimators,
                amp_n_estimators=args.n_estimators,
                coverages=args.coverages,
            )
            for system, metrics in result.items():
                rows.append(
                    row_from_metrics(
                        stress=stress,
                        episode=episode,
                        episode_seed=generated.seed,
                        system=system,
                        metrics=metrics,
                    )
                )
    ensure_no_bad_values(rows)
    write_block_outputs(
        args.output_dir,
        block="stress",
        rows=rows,
        key_fields=("suite", "episode"),
        group_fields=("suite",),
        run_config={
            "episodes_per_stress": args.episodes_per_stress,
            "seed": args.seed,
            "stresses": list(STRESSES),
            "bootstrap_repeats": args.bootstrap_repeats,
            "n_estimators": args.n_estimators,
            "device": args.device,
            "methods": list(args.methods),
            "coverages": list(args.coverages),
        },
        methods=tuple(args.methods),
    )


if __name__ == "__main__":
    main()
