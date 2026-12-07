"""Train sparse shrink/expand specialists around a frozen Residual source."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tabcon.models.epihead import TabPFNEpiRegressor, backbone_sha256

from tabcon.models.residual import clone_head
from tabcon.data.stream import GeneralDifficultyStream
from tabcon.models.specialists import (
    calibration_bucket,
    distribution_metrics_z,
    ensemble_logits,
    head_estimator_logits,
    load_head,
    materialize_episode,
    source_calibration_profile,
    sparse_specialist_loss,
)
from tabcon.training.runtime import (
    assert_backbone_version,
    checkpoint_hashes,
    make_base_regressor,
    write_json,
)
from tabcon.training.common import environment_versions, warmup_cosine_scheduler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--assignment-profile", type=Path, required=True)
    parser.add_argument("--prior-config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--query-size", type=int, default=256)
    parser.add_argument("--n-estimators", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--crps-weight", type=float, default=0.20)
    parser.add_argument("--owned-kl-weight", type=float, default=0.005)
    parser.add_argument("--off-task-kl-weight", type=float, default=0.02)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--warmup-fraction", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=5_000)
    parser.add_argument("--eval-tasks", type=int, default=192)
    parser.add_argument("--checkpoint-every", type=int, default=1_000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")


def save_head(
    target: Path,
    *,
    head: torch.nn.Module,
    role: str,
    step: int,
    config: dict[str, Any],
    backbone_hash: str,
) -> None:
    target.mkdir(parents=True, exist_ok=True)
    torch.save(
        {key: value.detach().cpu() for key, value in head.state_dict().items()},
        target / "epi_head.pt",
    )
    write_json(
        target / "epi_config.json",
        {
            "format_version": 1,
            "method": "sparse_calibration_specialist",
            "target_mode": "residual_mean",
            "residual_scale_mode": "std",
            "center": "native_mean",
            "checkpoint_role": role,
            "step": int(step),
            "backbone_sha256": backbone_hash,
            "training_config": config,
        },
    )


def save_checkpoint(
    run_dir: Path,
    *,
    name: str,
    step: int,
    shrink_head: torch.nn.Module,
    expand_head: torch.nn.Module,
    shrink_optimizer: torch.optim.Optimizer,
    expand_optimizer: torch.optim.Optimizer,
    shrink_scheduler: torch.optim.lr_scheduler.LRScheduler,
    expand_scheduler: torch.optim.lr_scheduler.LRScheduler,
    best_score: float,
    config: dict[str, Any],
    backbone_hash: str,
    counts: Counter[str],
    nonzero_grad_seen: dict[str, bool],
) -> Path:
    target = run_dir / "checkpoints" / name
    save_head(
        target / "shrink",
        head=shrink_head,
        role=f"{name}_shrink",
        step=step,
        config=config,
        backbone_hash=backbone_hash,
    )
    save_head(
        target / "expand",
        head=expand_head,
        role=f"{name}_expand",
        step=step,
        config=config,
        backbone_hash=backbone_hash,
    )
    torch.save(
        {
            "step": int(step),
            "best_score": float(best_score),
            "shrink_optimizer": shrink_optimizer.state_dict(),
            "expand_optimizer": expand_optimizer.state_dict(),
            "shrink_scheduler": shrink_scheduler.state_dict(),
            "expand_scheduler": expand_scheduler.state_dict(),
            "counts": dict(counts),
            "nonzero_grad_seen": nonzero_grad_seen,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
        },
        target / "training_state.pt",
    )
    write_json(
        run_dir / "latest_checkpoint.json",
        {"path": str(target.resolve()), "step": int(step), "updated_at": time.time()},
    )
    return target


@torch.no_grad()
def validate_specialists(
    *,
    model: TabPFNEpiRegressor,
    source_head: torch.nn.Module,
    shrink_head: torch.nn.Module,
    expand_head: torch.nn.Module,
    stream: GeneralDifficultyStream,
    tasks: int,
    seed: int,
    assignment_profile: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    systems = ("source", "shrink", "expand", "oracle_choice")
    rows: list[dict[str, Any]] = []
    for task_index in range(1, tasks + 1):
        generated = stream.sample(task_index)
        frozen = materialize_episode(
            model,
            generated.batch,
            estimator_seed=seed + 1_000_003 * task_index,
        )
        criterion = model.base_regressor.znorm_space_bardist_
        logits = {
            "source": ensemble_logits(head_estimator_logits(source_head, frozen)),
            "shrink": ensemble_logits(head_estimator_logits(shrink_head, frozen)),
            "expand": ensemble_logits(head_estimator_logits(expand_head, frozen)),
        }
        profile = source_calibration_profile(
            logits["source"], frozen.target_residual, criterion
        )
        bucket = calibration_bucket(
            profile.signed_error,
            expand_threshold=float(assignment_profile["expand_threshold"]),
            shrink_threshold=float(assignment_profile["shrink_threshold"]),
        )
        metrics = {
            name: distribution_metrics_z(value, frozen.target_residual, criterion)
            for name, value in logits.items()
        }
        probabilities = {name: value.softmax(dim=-1) for name, value in logits.items()}
        tv_source_shrink = float(
            (
                0.5
                * (probabilities["source"] - probabilities["shrink"]).abs().sum(dim=-1)
            )
            .mean()
            .item()
        )
        tv_source_expand = float(
            (
                0.5
                * (probabilities["source"] - probabilities["expand"]).abs().sum(dim=-1)
            )
            .mean()
            .item()
        )
        tv_shrink_expand = float(
            (
                0.5
                * (probabilities["shrink"] - probabilities["expand"]).abs().sum(dim=-1)
            )
            .mean()
            .item()
        )
        selected = min(metrics, key=lambda name: metrics[name]["wis_z"])
        metrics["oracle_choice"] = metrics[selected]
        for system in systems:
            rows.append(
                {
                    "task_index": task_index,
                    "task_seed": generated.seed,
                    "system": system,
                    "source_calibration_bucket": bucket,
                    "source_family": generated.source_family,
                    "proposal_stratum": generated.proposal_stratum,
                    "oracle_selected_expert": selected,
                    "tv_source_shrink": tv_source_shrink,
                    "tv_source_expand": tv_source_expand,
                    "tv_shrink_expand": tv_shrink_expand,
                    **profile.as_dict(),
                    **metrics[system],
                }
            )

    summary: dict[str, Any] = {
        "tasks": tasks,
        "fixed_validation_seed": seed,
        "systems": {},
        "buckets": {},
    }
    metric_names = (
        "nll_z",
        "crps_z",
        "wis_z",
        "coverage_50",
        "coverage_80",
        "coverage_90",
        "coverage_95",
        "length_95_z",
        "interval_score_95_z",
    )
    for system in systems:
        selected_rows = [row for row in rows if row["system"] == system]
        summary["systems"][system] = {
            name: float(np.mean([row[name] for row in selected_rows]))
            for name in metric_names
        }
    for bucket in ("expand", "default", "shrink"):
        summary["buckets"][bucket] = {}
        for system in systems:
            selected_rows = [
                row
                for row in rows
                if row["system"] == system
                and row["source_calibration_bucket"] == bucket
            ]
            if selected_rows:
                summary["buckets"][bucket][system] = {
                    "tasks": len(selected_rows),
                    "wis_z": float(np.mean([row["wis_z"] for row in selected_rows])),
                    "coverage_95": float(
                        np.mean([row["coverage_95"] for row in selected_rows])
                    ),
                    "length_95_z": float(
                        np.mean([row["length_95_z"] for row in selected_rows])
                    ),
                }
    choice_rows = [row for row in rows if row["system"] == "oracle_choice"]
    choice_counts = Counter(str(row["oracle_selected_expert"]) for row in choice_rows)
    summary["oracle_choice_counts"] = dict(choice_counts)
    source_rows = [row for row in rows if row["system"] == "source"]
    summary["distribution_diversity"] = {
        name: float(np.mean([row[name] for row in source_rows]))
        for name in (
            "tv_source_shrink",
            "tv_source_expand",
            "tv_shrink_expand",
        )
    }
    source_wis = summary["systems"]["source"]["wis_z"]
    oracle_wis = summary["systems"]["oracle_choice"]["wis_z"]
    summary["oracle_choice_wis_improvement_vs_source"] = float(
        (source_wis - oracle_wis) / max(source_wis, 1e-12)
    )
    calibration_error = sum(
        abs(summary["systems"]["oracle_choice"][f"coverage_{suffix}"] - nominal)
        for suffix, nominal in ((50, 0.50), (80, 0.80), (90, 0.90), (95, 0.95))
    )
    summary["selection_score"] = float(oracle_wis + 0.05 * calibration_error)
    return summary, rows


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[3]
    assert_backbone_version(project_root)
    for path in (args.source_checkpoint, args.assignment_profile, args.prior_config):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.steps < 1 or args.eval_tasks < 3:
        raise ValueError("Training and validation task counts must be positive.")
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    args.run_dir.mkdir(parents=True, exist_ok=args.resume)
    status_path = args.run_dir / "status.json"
    metrics_path = args.run_dir / "metrics.jsonl"
    manifest_path = args.run_dir / "episode_manifest.jsonl"
    assignment_profile = json.loads(args.assignment_profile.read_text(encoding="utf-8"))
    source_hashes = checkpoint_hashes(args.source_checkpoint)
    config: dict[str, Any] = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        {
            "method": "sparse_calibration_specialist_residual_moe",
            "training_data": "synthetic_only",
            "real_data_used": False,
            "assignment": "source_residual_signed_multilevel_coverage_error",
            "mapping_family_used_as_assignment": False,
            "specialists": ["shrink", "expand"],
            "default_expert": "frozen_source_residual",
            "owned_task_update": "oracle_nll_plus_crps_plus_small_source_kl",
            "off_task_update": "source_kl_only",
            "assignment_profile_sha256": sha256(args.assignment_profile),
            "source_checkpoint_hashes_before": source_hashes,
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "package_versions": environment_versions(),
        }
    )
    write_json(args.run_dir / "run_config.json", config)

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
    shrink_head = clone_head(source_head).to(args.device)
    expand_head = clone_head(source_head).to(args.device)
    shrink_optimizer = torch.optim.AdamW(
        shrink_head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    expand_optimizer = torch.optim.AdamW(
        expand_head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    updates = max(math.ceil(args.steps / args.grad_accum_steps), 1)
    shrink_scheduler = warmup_cosine_scheduler(
        shrink_optimizer, total_updates=updates, warmup_fraction=args.warmup_fraction
    )
    expand_scheduler = warmup_cosine_scheduler(
        expand_optimizer, total_updates=updates, warmup_fraction=args.warmup_fraction
    )
    shrink_optimizer.zero_grad(set_to_none=True)
    expand_optimizer.zero_grad(set_to_none=True)
    start_step = 0
    best_score = math.inf
    counts: Counter[str] = Counter()
    nonzero_grad_seen = {"shrink": False, "expand": False}
    initial_backbone_hash: str | None = None

    if args.resume:
        latest = json.loads(
            (args.run_dir / "latest_checkpoint.json").read_text(encoding="utf-8")
        )
        checkpoint = Path(latest["path"])
        shrink_head.load_state_dict(
            torch.load(
                checkpoint / "shrink/epi_head.pt",
                map_location=args.device,
                weights_only=True,
            )
        )
        expand_head.load_state_dict(
            torch.load(
                checkpoint / "expand/epi_head.pt",
                map_location=args.device,
                weights_only=True,
            )
        )
        state = torch.load(
            checkpoint / "training_state.pt", map_location="cpu", weights_only=False
        )
        checkpoint_metadata = json.loads(
            (checkpoint / "shrink/epi_config.json").read_text(encoding="utf-8")
        )
        initial_backbone_hash = str(checkpoint_metadata["backbone_sha256"])
        start_step = int(state["step"])
        best_score = float(state["best_score"])
        counts = Counter({str(k): int(v) for k, v in state["counts"].items()})
        nonzero_grad_seen = {
            str(k): bool(v) for k, v in state["nonzero_grad_seen"].items()
        }
        shrink_optimizer.load_state_dict(state["shrink_optimizer"])
        expand_optimizer.load_state_dict(state["expand_optimizer"])
        shrink_scheduler.load_state_dict(state["shrink_scheduler"])
        expand_scheduler.load_state_dict(state["expand_scheduler"])
        torch.set_rng_state(state["torch_rng_state"])
        if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    else:
        for key, value in shrink_head.state_dict().items():
            torch.testing.assert_close(value, expand_head.state_dict()[key])
            torch.testing.assert_close(value, source_head.state_dict()[key])

    train_stream = GeneralDifficultyStream(
        base_seed=args.seed + 31_000_007,
        prior_config=args.prior_config,
        split="train",
        query_size=args.query_size,
    )
    validation_stream = GeneralDifficultyStream(
        base_seed=args.seed + 43_000_009,
        prior_config=args.prior_config,
        split="validation",
        query_size=args.query_size,
    )
    started = time.time()
    try:
        for step in range(start_step + 1, args.steps + 1):
            generated = train_stream.sample(step)
            frozen = materialize_episode(
                model,
                generated.batch,
                estimator_seed=args.seed + 101 * step,
            )
            current_hash = backbone_sha256(base)
            if initial_backbone_hash is None:
                initial_backbone_hash = current_hash
                save_head(
                    args.run_dir / "initial/shrink",
                    head=shrink_head,
                    role="initial_shrink",
                    step=0,
                    config=config,
                    backbone_hash=initial_backbone_hash,
                )
                save_head(
                    args.run_dir / "initial/expand",
                    head=expand_head,
                    role="initial_expand",
                    step=0,
                    config=config,
                    backbone_hash=initial_backbone_hash,
                )
            elif current_hash != initial_backbone_hash:
                raise RuntimeError("Frozen TabPFN backbone hash changed.")
            criterion = base.znorm_space_bardist_
            source_estimator_logits = head_estimator_logits(source_head, frozen)
            source_logits = ensemble_logits(source_estimator_logits)
            profile = source_calibration_profile(
                source_logits, frozen.target_residual, criterion
            )
            bucket = calibration_bucket(
                profile.signed_error,
                expand_threshold=float(assignment_profile["expand_threshold"]),
                shrink_threshold=float(assignment_profile["shrink_threshold"]),
            )
            shrink_estimator_logits = head_estimator_logits(shrink_head, frozen)
            expand_estimator_logits = head_estimator_logits(expand_head, frozen)
            shrink_loss = sparse_specialist_loss(
                student_logits=shrink_estimator_logits,
                source_logits=source_estimator_logits,
                target=frozen.target_residual,
                criterion=criterion,
                owned=bucket == "shrink",
                crps_weight=args.crps_weight,
                owned_kl_weight=args.owned_kl_weight,
                off_task_kl_weight=args.off_task_kl_weight,
            )
            expand_loss = sparse_specialist_loss(
                student_logits=expand_estimator_logits,
                source_logits=source_estimator_logits,
                target=frozen.target_residual,
                criterion=criterion,
                owned=bucket == "expand",
                crps_weight=args.crps_weight,
                owned_kl_weight=args.owned_kl_weight,
                off_task_kl_weight=args.off_task_kl_weight,
            )
            total = shrink_loss.total + expand_loss.total
            if not torch.isfinite(total):
                raise FloatingPointError(f"Non-finite specialist loss at step {step}.")
            (total / args.grad_accum_steps).backward()

            counts[f"assignment:{bucket}"] += 1
            counts[f"source:{generated.source_family}"] += 1
            counts[f"proposal:{generated.proposal_stratum}"] += 1
            append_jsonl(
                manifest_path,
                {
                    "step": step,
                    "assignment": bucket,
                    **profile.as_dict(),
                    **generated.metadata(),
                },
            )

            shrink_grad: float | None = None
            expand_grad: float | None = None
            if step % args.grad_accum_steps == 0 or step == args.steps:
                shrink_grad = float(
                    torch.nn.utils.clip_grad_norm_(
                        shrink_head.parameters(), args.max_grad_norm
                    ).item()
                )
                expand_grad = float(
                    torch.nn.utils.clip_grad_norm_(
                        expand_head.parameters(), args.max_grad_norm
                    ).item()
                )
                nonzero_grad_seen["shrink"] |= shrink_grad > 0.0
                nonzero_grad_seen["expand"] |= expand_grad > 0.0
                shrink_optimizer.step()
                expand_optimizer.step()
                shrink_optimizer.zero_grad(set_to_none=True)
                expand_optimizer.zero_grad(set_to_none=True)
                shrink_scheduler.step()
                expand_scheduler.step()

            if step == start_step + 1 or step % args.log_every == 0:
                payload = {
                    "kind": "train",
                    "step": step,
                    "steps": args.steps,
                    "assignment": bucket,
                    "total_loss": float(total.detach().item()),
                    "shrink_loss": float(shrink_loss.total.detach().item()),
                    "expand_loss": float(expand_loss.total.detach().item()),
                    "shrink_nll": float(shrink_loss.nll.detach().item()),
                    "expand_nll": float(expand_loss.nll.detach().item()),
                    "shrink_crps": float(shrink_loss.crps.detach().item()),
                    "expand_crps": float(expand_loss.crps.detach().item()),
                    "shrink_source_kl": float(shrink_loss.source_kl.detach().item()),
                    "expand_source_kl": float(expand_loss.source_kl.detach().item()),
                    "shrink_grad_norm": shrink_grad,
                    "expand_grad_norm": expand_grad,
                    "learning_rate": float(shrink_optimizer.param_groups[0]["lr"]),
                    "elapsed_seconds": time.time() - started,
                    **profile.as_dict(),
                    **generated.metadata(),
                }
                append_jsonl(metrics_path, payload)
                write_json(
                    status_path,
                    {
                        "status": "training",
                        "step": step,
                        "steps": args.steps,
                        "assignment": bucket,
                        "total_loss": payload["total_loss"],
                        "counts": dict(counts),
                        "nonzero_grad_seen": nonzero_grad_seen,
                        "elapsed_seconds": payload["elapsed_seconds"],
                    },
                )

            if args.eval_every > 0 and (
                step % args.eval_every == 0 or step == args.steps
            ):
                shrink_head.eval()
                expand_head.eval()
                validation, validation_rows = validate_specialists(
                    model=model,
                    source_head=source_head,
                    shrink_head=shrink_head,
                    expand_head=expand_head,
                    stream=validation_stream,
                    tasks=args.eval_tasks,
                    seed=args.seed + 59_000_021,
                    assignment_profile=assignment_profile,
                )
                shrink_head.train()
                expand_head.train()
                append_jsonl(
                    metrics_path, {"kind": "validation", "step": step, **validation}
                )
                validation_dir = args.run_dir / "validation" / f"step_{step:06d}"
                validation_dir.mkdir(parents=True, exist_ok=True)
                write_json(validation_dir / "summary.json", validation)
                with (validation_dir / "raw_metrics.csv").open(
                    "w", newline="", encoding="utf-8"
                ) as handle:
                    writer = csv.DictWriter(
                        handle, fieldnames=sorted(validation_rows[0])
                    )
                    writer.writeheader()
                    writer.writerows(validation_rows)
                if float(validation["selection_score"]) < best_score:
                    assert initial_backbone_hash is not None
                    best_score = float(validation["selection_score"])
                    best_dir = args.run_dir / "best_pair"
                    if best_dir.exists():
                        shutil.rmtree(best_dir)
                    save_head(
                        best_dir / "shrink",
                        head=shrink_head,
                        role="best_pair_shrink",
                        step=step,
                        config=config,
                        backbone_hash=initial_backbone_hash,
                    )
                    save_head(
                        best_dir / "expand",
                        head=expand_head,
                        role="best_pair_expand",
                        step=step,
                        config=config,
                        backbone_hash=initial_backbone_hash,
                    )
                    write_json(
                        best_dir / "selection.json",
                        {
                            "step": step,
                            "selection_score": best_score,
                            "fixed_validation_seed": args.seed + 59_000_021,
                            "fixed_validation_tasks": args.eval_tasks,
                            "validation": validation,
                        },
                    )

            if step % args.checkpoint_every == 0 or step == args.steps:
                current_hash = backbone_sha256(base)
                assert initial_backbone_hash is not None
                if current_hash != initial_backbone_hash:
                    raise RuntimeError("Frozen TabPFN backbone hash changed.")
                save_checkpoint(
                    args.run_dir,
                    name=f"step_{step:06d}",
                    step=step,
                    shrink_head=shrink_head,
                    expand_head=expand_head,
                    shrink_optimizer=shrink_optimizer,
                    expand_optimizer=expand_optimizer,
                    shrink_scheduler=shrink_scheduler,
                    expand_scheduler=expand_scheduler,
                    best_score=best_score,
                    config=config,
                    backbone_hash=initial_backbone_hash,
                    counts=counts,
                    nonzero_grad_seen=nonzero_grad_seen,
                )

        assert initial_backbone_hash is not None
        if not all(nonzero_grad_seen.values()):
            raise RuntimeError(
                f"One specialist never received a nonzero gradient: {nonzero_grad_seen}"
            )
        save_head(
            args.run_dir / "final/shrink",
            head=shrink_head,
            role="final_shrink",
            step=args.steps,
            config=config,
            backbone_hash=initial_backbone_hash,
        )
        save_head(
            args.run_dir / "final/expand",
            head=expand_head,
            role="final_expand",
            step=args.steps,
            config=config,
            backbone_hash=initial_backbone_hash,
        )
        source_hashes_after = checkpoint_hashes(args.source_checkpoint)
        if source_hashes_after != source_hashes:
            raise RuntimeError("Source checkpoint hash changed.")
        summary = {
            "status": "finished",
            "step": args.steps,
            "steps": args.steps,
            "best_selection_score": best_score,
            "best_pair": json.loads(
                (args.run_dir / "best_pair/selection.json").read_text(encoding="utf-8")
            ),
            "counts": dict(counts),
            "nonzero_grad_seen": nonzero_grad_seen,
            "backbone_sha256": initial_backbone_hash,
            "source_checkpoint_hashes_before": source_hashes,
            "source_checkpoint_hashes_after": source_hashes_after,
            "source_checkpoint_unchanged": True,
            "elapsed_seconds": time.time() - started,
        }
        write_json(args.run_dir / "summary.json", summary)
        write_json(status_path, summary)
    except Exception as error:
        write_json(
            status_path,
            {
                "status": "failed",
                "step": int(locals().get("step", start_step)),
                "steps": args.steps,
                "counts": dict(counts),
                "nonzero_grad_seen": nonzero_grad_seen,
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise


if __name__ == "__main__":
    main()
