"""Calibrate sparse specialist ownership on fixed synthetic-only tasks."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tabcon.models.epihead import TabPFNEpiRegressor, backbone_sha256

from tabcon.data.stream import GeneralDifficultyStream
from tabcon.models.specialists import (
    calibration_bucket,
    ensemble_logits,
    head_estimator_logits,
    load_head,
    materialize_episode,
    source_calibration_profile,
)
from tabcon.training.runtime import (
    assert_backbone_version,
    checkpoint_hashes,
    make_base_regressor,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--prior-config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tasks", type=int, default=512)
    parser.add_argument("--query-size", type=int, default=256)
    parser.add_argument("--n-estimators", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[3]
    assert_backbone_version(project_root)
    if args.tasks < 12 or args.query_size < 32:
        raise ValueError("Calibration needs at least 12 tasks and 32 queries.")
    if not args.source_checkpoint.exists() or not args.prior_config.exists():
        raise FileNotFoundError("Source checkpoint or prior config is missing.")
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.output_dir / "status.json"
    profile_path = args.output_dir / "assignment_profile.json"
    source_hashes_before = checkpoint_hashes(args.source_checkpoint)
    write_json(
        status_path,
        {"status": "running", "completed_tasks": 0, "tasks": args.tasks},
    )

    base = make_base_regressor(
        seed=args.seed,
        n_estimators=args.n_estimators,
        device=args.device,
    )
    source_head = load_head(args.source_checkpoint, args.device)
    source_head.requires_grad_(False).eval()
    model = TabPFNEpiRegressor(
        base,
        epi_head=source_head,
        target_mode="residual_mean",
        residual_scale_mode="std",
    )
    stream = GeneralDifficultyStream(
        base_seed=args.seed + 70_000_001,
        prior_config=args.prior_config,
        split="validation",
        query_size=args.query_size,
    )
    rows: list[dict[str, Any]] = []
    initial_backbone_hash: str | None = None
    started = time.time()
    try:
        for task_index in range(1, args.tasks + 1):
            generated = stream.sample(task_index)
            frozen = materialize_episode(
                model,
                generated.batch,
                estimator_seed=args.seed + 1_000_003 * task_index,
            )
            current_hash = backbone_sha256(base)
            if initial_backbone_hash is None:
                initial_backbone_hash = current_hash
            elif current_hash != initial_backbone_hash:
                raise RuntimeError("Frozen backbone hash changed during calibration.")
            criterion = base.znorm_space_bardist_
            logits = ensemble_logits(head_estimator_logits(source_head, frozen))
            profile = source_calibration_profile(
                logits, frozen.target_residual, criterion
            )
            rows.append(
                {
                    "task_index": task_index,
                    "task_seed": generated.seed,
                    "source_family": generated.source_family,
                    "proposal_stratum": generated.proposal_stratum,
                    "n_context": frozen.n_context,
                    "n_features": frozen.n_features,
                    **profile.as_dict(),
                }
            )
            if task_index == 1 or task_index % 10 == 0 or task_index == args.tasks:
                write_json(
                    status_path,
                    {
                        "status": "running",
                        "completed_tasks": task_index,
                        "tasks": args.tasks,
                        "elapsed_seconds": time.time() - started,
                    },
                )

        scores = np.asarray(
            [row["source_calibration_signed_error"] for row in rows], dtype=float
        )
        q10, q25, q33, q50, q67, q75, q90 = np.quantile(
            scores, [0.10, 0.25, 1.0 / 3.0, 0.50, 2.0 / 3.0, 0.75, 0.90]
        )
        for row in rows:
            row["assignment"] = calibration_bucket(
                float(row["source_calibration_signed_error"]),
                expand_threshold=float(q33),
                shrink_threshold=float(q67),
            )
        counts = Counter(str(row["assignment"]) for row in rows)
        payload = {
            "format_version": 1,
            "method": "sparse_calibration_specialist_assignment",
            "training_data": "synthetic_only",
            "tasks": args.tasks,
            "query_size": args.query_size,
            "n_estimators": args.n_estimators,
            "seed": args.seed,
            "score_definition": (
                "weighted signed central-coverage error over 50/80/90/95; "
                "positive means source overcoverage"
            ),
            "weights": {"50": 0.25, "80": 0.50, "90": 1.00, "95": 2.00},
            "expand_threshold": float(q33),
            "shrink_threshold": float(q67),
            "quantiles": {
                "q10": float(q10),
                "q25": float(q25),
                "q33": float(q33),
                "q50": float(q50),
                "q67": float(q67),
                "q75": float(q75),
                "q90": float(q90),
            },
            "assignment_counts": dict(counts),
            "mapping_family_used_as_assignment": False,
            "proposal_stratum_used_as_assignment": False,
            "source_checkpoint_hashes": source_hashes_before,
            "backbone_sha256": initial_backbone_hash,
        }
        write_csv(args.output_dir / "calibration_tasks.csv", rows)
        write_json(profile_path, payload)
        source_hashes_after = checkpoint_hashes(args.source_checkpoint)
        if source_hashes_after != source_hashes_before:
            raise RuntimeError("Source checkpoint changed during calibration.")
        write_json(
            status_path,
            {
                "status": "finished",
                "completed_tasks": args.tasks,
                "tasks": args.tasks,
                "assignment_counts": dict(counts),
                "elapsed_seconds": time.time() - started,
            },
        )
    except Exception as error:
        write_json(
            status_path,
            {
                "status": "failed",
                "completed_tasks": len(rows),
                "tasks": args.tasks,
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise


if __name__ == "__main__":
    main()
