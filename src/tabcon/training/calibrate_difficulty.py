"""Calibrate oracle-residual difficulty strata for the final RL objective."""

from __future__ import annotations
import argparse
from pathlib import Path
from typing import Any
import numpy as np
import torch
from tabcon.models.epihead import TabPFNEpiRegressor
from tabcon.data.stream import GeneralDifficultyStream
from tabcon.models.residual import (
    load_head,
    materialize_episode,
    difficulty_from_target,
)
from tabcon.training.runtime import append_jsonl, write_json, make_base_regressor


@torch.no_grad()
def calibrate_difficulty(
    *,
    model: TabPFNEpiRegressor,
    stream: GeneralDifficultyStream,
    tasks: int,
    seed: int,
    output_path: Path,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for index in range(1, tasks + 1):
        generated = stream.sample(index)
        frozen = materialize_episode(
            model,
            generated.batch,
            estimator_seed=seed + 1_000_003 * index,
        )
        difficulty = difficulty_from_target(frozen.target_residual)
        row = {
            "task_index": index,
            **difficulty.as_dict(),
            **generated.metadata(),
        }
        rows.append(row)
        append_jsonl(output_path.with_suffix(".jsonl"), row)
    scores = np.asarray([row["difficulty_score"] for row in rows], dtype=float)
    q10, q25, q50, q75, q90 = np.quantile(scores, [0.10, 0.25, 0.50, 0.75, 0.90])
    scale = max(float((q75 - q25) / 2.0), 0.10)
    payload = {
        "tasks": int(tasks),
        "location": float(q50),
        "scale": scale,
        "score_quantiles": {
            "q10": float(q10),
            "q25": float(q25),
            "q50": float(q50),
            "q75": float(q75),
            "q90": float(q90),
        },
        "definition": "log(weighted q50/q80/q90/q95 abs residual plus RMSE)",
        "mapping_family_used": False,
    }
    write_json(output_path, payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--prior-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tasks", type=int, default=192)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    base = make_base_regressor(seed=args.seed, n_estimators=2, device=args.device)
    head = load_head(args.source_checkpoint, args.device).requires_grad_(False).eval()
    model = TabPFNEpiRegressor(
        base, epi_head=head, target_mode="residual_mean", residual_scale_mode="std"
    )
    stream = GeneralDifficultyStream(
        base_seed=args.seed + 7_000_001,
        prior_config=args.prior_config,
        split="validation",
        query_size=128,
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    calibrate_difficulty(
        model=model,
        stream=stream,
        tasks=args.tasks,
        seed=args.seed + 17_000_003,
        output_path=args.output_dir / "difficulty_calibration.json",
    )


if __name__ == "__main__":
    main()
