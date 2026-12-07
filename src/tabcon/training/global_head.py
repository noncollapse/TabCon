"""Train EpiHead on online PFN-style episodes with the real frozen TabPFN v3."""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion
from tabcon.models.epihead import TabPFNEpiRegressor, backbone_sha256

from tabcon.training.common import (
    assert_backbone_gradients_absent,
    assert_nonzero_head_gradient,
    estimator_count_for_step,
    environment_versions,
    evaluate_composite,
    generated_metadata,
    make_generator,
    parse_estimator_choices,
    warmup_cosine_scheduler,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2_000)
    parser.add_argument("--n-estimators", type=int, default=1)
    parser.add_argument("--n-estimator-choices", default="")
    parser.add_argument(
        "--ensemble-loss", choices=("estimator_wise",), default="estimator_wise"
    )
    parser.add_argument("--n-query", type=int)
    parser.add_argument("--real-x-cache", type=Path)
    parser.add_argument(
        "--real-x-probability",
        type=float,
        default=0.0,
        choices=(0.0,),
        help=(
            "Training-time probability of sampling CC18 covariates. Canonical "
            "SCM generator training keeps this at 0.0; CC18 real-X is reserved "
            "for validation/audit semisynthetic suites."
        ),
    )
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=1_000)
    parser.add_argument("--eval-episodes", type=int, default=32)
    parser.add_argument("--early-stop-patience", type=int, default=5)
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--warmup-fraction", type=float, default=0.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--target-mode",
        choices=("residual_mean",),
        default="residual_mean",
        help="Learn (f - native_mean) / y_context_std.",
    )
    parser.add_argument(
        "--residual-scale-mode",
        choices=("std",),
        default="std",
        help="Context standard deviation used for residual targets.",
    )
    parser.add_argument(
        "--residual-scale-min",
        type=float,
        default=1e-20,
        help="Lower clamp for residual raw scale.",
    )
    parser.add_argument(
        "--residual-scale-max",
        type=float,
        help="Optional upper clamp for residual raw scale.",
    )
    return parser.parse_args()


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def git_sha() -> str:
    return "cafab9846ae8a8a68b55625fd8a75421360d40fd"


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

    run_dir = args.output_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    episode_manifest_path = run_dir / "episode_manifest.jsonl"
    config = vars(args).copy()
    for key, value in list(config.items()):
        if isinstance(value, Path):
            config[key] = str(value)
    estimator_choices = (
        parse_estimator_choices(args.n_estimator_choices)
        if args.n_estimator_choices
        else (args.n_estimators,)
    )
    config["resolved_estimator_choices"] = list(estimator_choices)
    config["dataset_micro_batch"] = 1
    config.update(
        {
            "tabpfn_git_sha": git_sha(),
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "package_versions": environment_versions(),
        }
    )
    (run_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    base = TabPFNRegressor.create_default_for_version(
        ModelVersion.V3,
        n_estimators=args.n_estimators,
        auto_scale_n_estimators=False,
        device=args.device,
        fit_mode="fit_preprocessors",
        inference_precision=("autocast" if args.device != "cpu" else torch.float32),
        show_progress_bar=False,
        random_state=args.seed,
    )
    config["model_path"] = str(base.model_path)
    (run_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    model = TabPFNEpiRegressor(
        base,
        target_mode=args.target_mode,
        residual_scale_mode=args.residual_scale_mode,
        residual_scale_min=args.residual_scale_min,
        residual_scale_max=args.residual_scale_max,
    )
    train_generator = make_generator(
        seed=args.seed,
        n_query=args.n_query,
        real_x_cache=args.real_x_cache,
        real_x_split="train",
        real_x_probability=args.real_x_probability,
    )

    optimizer: torch.optim.Optimizer | None = None
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
    initial_backbone_hash: str | None = None
    best_state: dict[str, torch.Tensor] | None = None
    best_eval_nll = float("inf")
    best_selection_score = float("inf")
    best_was_eligible = False
    bad_eval_count = 0
    started = time.time()
    completed_updates = 0

    for step in range(1, args.steps + 1):
        generated = train_generator.sample(step)
        episode_estimators = estimator_count_for_step(
            seed=args.seed,
            step=step,
            fixed=args.n_estimators,
            choices=estimator_choices,
        )
        append_jsonl(
            episode_manifest_path,
            {
                "step": step,
                "episode_seed": generated.seed,
                "episode": generated_metadata(generated),
                "episode_n_estimators": episode_estimators,
            },
        )
        base.n_estimators = episode_estimators
        base.random_state = args.seed + step
        try:
            model.fit_context(generated.batch)
        except torch.cuda.OutOfMemoryError:
            base.memory_saving_mode = True
            torch.cuda.empty_cache()
            append_jsonl(
                metrics_path,
                {"kind": "oom_retry", "step": step, "phase": "fit_context"},
            )
            model.fit_context(generated.batch)
        assert model.epi_head is not None
        if optimizer is None:
            reset_head = True
            if reset_head:
                for module in model.epi_head.modules():
                    reset = getattr(module, "reset_parameters", None)
                    if callable(reset):
                        reset()
            config["head_initialization"] = (
                "reset" if reset_head else "native_projection_copy"
            )
            (run_dir / "run_config.json").write_text(
                json.dumps(config, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            optimizer = torch.optim.AdamW(
                model.epi_head.parameters(),
                lr=args.learning_rate,
                weight_decay=args.weight_decay,
            )
            scheduler = warmup_cosine_scheduler(
                optimizer,
                total_updates=max(int(np.ceil(args.steps / args.grad_accum_steps)), 1),
                warmup_fraction=args.warmup_fraction,
            )
            optimizer.zero_grad(set_to_none=True)
            initial_backbone_hash = backbone_sha256(base)
            model.save_sidecar(
                run_dir / "initial_head",
                metadata={**config, "backbone_sha256": initial_backbone_hash},
            )

        model.epi_head.train()
        try:
            loss = model.oracle_nll(generated.batch, ensemble_loss=args.ensemble_loss)
        except torch.cuda.OutOfMemoryError:
            base.memory_saving_mode = True
            torch.cuda.empty_cache()
            append_jsonl(
                metrics_path,
                {"kind": "oom_retry", "step": step, "phase": "forward_loss"},
            )
            model.fit_context(generated.batch)
            try:
                loss = model.oracle_nll(
                    generated.batch, ensemble_loss=args.ensemble_loss
                )
            except torch.cuda.OutOfMemoryError:
                (run_dir / "hard_oom.json").write_text(
                    json.dumps(
                        {
                            "step": step,
                            "episode_seed": generated.seed,
                            "episode": generated_metadata(generated),
                            "memory_saving_mode": True,
                        },
                        indent=2,
                        sort_keys=True,
                    ),
                    encoding="utf-8",
                )
                raise
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}: {loss.item()}")
        (loss / args.grad_accum_steps).backward()
        if step == 1:
            assert_nonzero_head_gradient(model.epi_head)
        grad_norm: float | None = None
        if step % args.grad_accum_steps == 0 or step == args.steps:
            assert_backbone_gradients_absent(base)
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    model.epi_head.parameters(),
                    args.max_grad_norm,
                ).item()
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            completed_updates += 1

        if step == 1 or step % args.log_every == 0:
            append_jsonl(
                metrics_path,
                {
                    "kind": "train",
                    "step": step,
                    "loss": float(loss.detach().item()),
                    "grad_norm": grad_norm,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "elapsed_seconds": time.time() - started,
                    "episode": generated_metadata(generated),
                    "episode_seed": generated.seed,
                    "episode_n_estimators": episode_estimators,
                    "optimizer_updates": completed_updates,
                    "gpu_memory_bytes": (
                        int(torch.cuda.max_memory_allocated())
                        if torch.cuda.is_available()
                        else 0
                    ),
                },
            )

        should_eval = step == args.steps or (
            args.eval_every > 0 and step % args.eval_every == 0
        )
        if should_eval:
            evaluation = evaluate_composite(
                model,
                head="bar",
                seed=10_000_000 + args.seed,
                in_prior_episodes=args.eval_episodes,
                real_x_cache=args.real_x_cache,
                formal_n_estimators=8,
            )
            append_jsonl(metrics_path, {"kind": "eval", "step": step, **evaluation})
            eval_nll = evaluation["nll_mean"]
            eligible = bool(evaluation.get("selection_eligible", 1.0))
            selection_score = float(evaluation.get("selection_score", eval_nll))
            improved = (eligible and not best_was_eligible) or (
                eligible == best_was_eligible and selection_score < best_selection_score
            )
            if improved:
                best_eval_nll = eval_nll
                best_selection_score = selection_score
                best_was_eligible = eligible
                best_state = copy.deepcopy(model.epi_head.state_dict())
                bad_eval_count = 0
            else:
                bad_eval_count += 1
            if not args.no_early_stop and bad_eval_count >= args.early_stop_patience:
                break

    assert optimizer is not None and model.epi_head is not None
    final_state = copy.deepcopy(model.epi_head.state_dict())
    final_backbone_hash = backbone_sha256(base)
    if initial_backbone_hash != final_backbone_hash:
        raise RuntimeError("Frozen TabPFN backbone changed during EpiHead training.")
    model.save_sidecar(
        run_dir / "final",
        metadata={
            **config,
            "backbone_sha256": final_backbone_hash,
            "completed_steps": step,
            "optimizer_updates": completed_updates,
            "checkpoint_role": "final",
        },
    )
    if best_state is not None:
        model.epi_head.load_state_dict(best_state)

    metadata = {
        **config,
        "backbone_sha256": final_backbone_hash,
        "best_eval_nll": best_eval_nll,
        "best_selection_score": best_selection_score,
        "best_selection_eligible": best_was_eligible,
        "completed_steps": step,
        "optimizer_updates": completed_updates,
        "final_state_saved": bool(final_state),
        "elapsed_seconds": time.time() - started,
    }
    model.save_sidecar(run_dir / "best", metadata=metadata)
    (run_dir / "summary.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
