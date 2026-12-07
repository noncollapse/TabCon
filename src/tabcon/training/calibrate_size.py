"""Build synthetic task-size strata for training validation summaries."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from tabcon.data.stream import GeneralDifficultyStream
from tabcon.training.runtime import assert_backbone_version, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prior-config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tasks", type=int, default=4096)
    parser.add_argument("--query-size", type=int, default=32)
    return parser.parse_args()


def bucket(value: int, lower: float, upper: float) -> str:
    if value <= lower:
        return "low"
    if value >= upper:
        return "high"
    return "middle"


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[3]
    assert_backbone_version(project_root)
    if args.tasks < 32:
        raise ValueError("Size calibration requires at least 32 tasks.")
    if not args.prior_config.is_file():
        raise FileNotFoundError(args.prior_config)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    stream = GeneralDifficultyStream(
        base_seed=args.seed + 271_000_003,
        prior_config=args.prior_config,
        split="train",
        query_size=args.query_size,
    )
    rows: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    for task_index in range(1, args.tasks + 1):
        generated = stream.sample(task_index)
        n_context = int(generated.batch.X_context_raw.shape[0])
        n_features = int(generated.batch.X_context_raw.shape[1])
        source_counts[generated.source_family] += 1
        rows.append(
            {
                "task_index": task_index,
                "task_seed": generated.seed,
                "source_family": generated.source_family,
                "proposal_stratum": generated.proposal_stratum,
                "n_context": n_context,
                "n_features": n_features,
            }
        )
    context = np.asarray([row["n_context"] for row in rows], dtype=float)
    features = np.asarray([row["n_features"] for row in rows], dtype=float)
    context_quantiles = np.quantile(context, [1 / 3, 2 / 3])
    feature_quantiles = np.quantile(features, [1 / 3, 2 / 3])
    joint_counts: Counter[str] = Counter()
    for row in rows:
        context_bucket = bucket(
            int(row["n_context"]), context_quantiles[0], context_quantiles[1]
        )
        feature_bucket = bucket(
            int(row["n_features"]), feature_quantiles[0], feature_quantiles[1]
        )
        row["context_bucket"] = context_bucket
        row["feature_bucket"] = feature_bucket
        row["joint_size_bucket"] = f"{context_bucket}:{feature_bucket}"
        joint_counts[row["joint_size_bucket"]] += 1
    profile = {
        "format_version": 1,
        "method": "synthetic_mixture_generator_task_size_profile",
        "training_data": "synthetic_only",
        "seed": args.seed,
        "tasks": args.tasks,
        "query_size_for_generation": args.query_size,
        "context_q33": float(context_quantiles[0]),
        "context_q67": float(context_quantiles[1]),
        "feature_q33": float(feature_quantiles[0]),
        "feature_q67": float(feature_quantiles[1]),
        "source_counts": dict(source_counts),
        "joint_size_counts": dict(joint_counts),
    }
    write_json(args.output_dir / "size_profile.json", profile)
    write_json(
        args.output_dir / "run_config.json",
        {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    )
    with (args.output_dir / "raw_size_tasks.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output_dir / "status.json", {"status": "finished", **profile})


if __name__ == "__main__":
    main()
