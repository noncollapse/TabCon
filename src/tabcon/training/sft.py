"""SFT stage for the final embedding-attention Top-2 router."""

from __future__ import annotations
from tabcon.models.checkpoints import load_router
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any
import numpy as np
import torch
from tabcon.models.epihead import TabPFNEpiRegressor, backbone_sha256
from tabcon.data.stream import GeneralDifficultyStream
from tabcon.models.router import (
    mixture_logits,
    DirectProperScoreTaskRouter,
    EMBEDDING_TASK_INPUT_SCHEMA,
    TASK_EMBEDDING_TOP2_DIRECT_METHOD,
    direct_router_inputs,
    model_config,
    router_forward_inputs,
)
from tabcon.training.validation import evaluate_direct_router, size_bucket
from tabcon.models.specialists import (
    distribution_metrics_z,
    load_head,
    materialize_episode,
    midpoint_crps,
    parameter_count,
    state_dict_cpu,
)
from tabcon.training.experts import task_distributions
from tabcon.training.runtime import (
    assert_backbone_version,
    make_base_regressor,
    write_json,
)
from tabcon.training.common import warmup_cosine_scheduler


def parse_query_cycle(value: str) -> tuple[int, ...]:
    result = tuple((int(item.strip()) for item in value.split(",") if item.strip()))
    if not result or any((item < 32 for item in result)):
        raise argparse.ArgumentTypeError("Query cycle entries must be >=32.")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-checkpoint", type=Path, required=True)
    parser.add_argument("--specialist-checkpoint", type=Path, required=True)
    parser.add_argument("--assignment-profile", type=Path, required=True)
    parser.add_argument("--size-profile", type=Path, required=True)
    parser.add_argument("--prior-config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument(
        "--query-cycle", type=parse_query_cycle, default=(64, 128, 256, 256)
    )
    parser.add_argument("--nominal-query-size", type=int, default=256)
    parser.add_argument("--n-estimators", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--crps-weight", type=float, default=1.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--warmup-fraction", type=float, default=0.05)
    parser.add_argument("--embedding-hidden", type=int, default=96)
    parser.add_argument("--token-hidden", type=int, default=96)
    parser.add_argument("--routing-temperature", type=float, default=1.0)
    parser.add_argument("--attention-pool-heads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=2500)
    parser.add_argument("--eval-tasks", type=int, default=192)
    parser.add_argument("--eval-query-size", type=int, default=256)
    parser.add_argument("--checkpoint-every", type=int, default=2500)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.set_defaults(
        **{
            "input_schema": "embedding_attention_task_v1",
            "pooling_mode": "attention",
            "expert_set": "source_shrink_expand",
            "top_k": 2,
            "size_dropout_probability": 0.0,
            "training_objective": "mixture_nll_crps",
        }
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frozen_file_hashes(
    source_checkpoint: Path, specialist_checkpoint: Path
) -> dict[str, str]:
    paths = (
        source_checkpoint / "epi_head.pt",
        source_checkpoint / "epi_config.json",
        specialist_checkpoint / "shrink/epi_head.pt",
        specialist_checkpoint / "shrink/epi_config.json",
        specialist_checkpoint / "expand/epi_head.pt",
        specialist_checkpoint / "expand/epi_config.json",
    )
    return {str(path.resolve()): sha256(path) for path in paths}


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def save_router(
    target: Path,
    *,
    router: DirectProperScoreTaskRouter,
    step: int,
    role: str,
    config: dict[str, Any],
    validation: dict[str, Any] | None,
) -> None:
    target.mkdir(parents=True, exist_ok=True)
    objective = str(config.get("training_objective", "mixture_nll_crps"))
    method = TASK_EMBEDDING_TOP2_DIRECT_METHOD
    torch.save(
        {
            "format_version": 2,
            "method": method,
            "step": int(step),
            "role": role,
            "model_config": model_config(router),
            "state_dict": state_dict_cpu(router),
            "training_config": config,
            "validation": validation,
        },
        target / "router.pt",
    )
    write_json(
        target / "router_config.json",
        {
            "format_version": 2,
            "method": method,
            "step": int(step),
            "role": role,
            "experts": list(router.expert_names),
            "source_role": "selectable_expert",
            "mixture": "probability_space_on_common_residual_support",
            "routing_scope": "task_level_only",
            "query_specific_offset": False,
            "training_objective": objective,
            "pseudo_expert_target": False,
            "route_kl": False,
            "query_count_is_router_input": False,
            "router_input_schema": router.input_schema,
            "router_inputs": ["tabpfn_final_query_embeddings"],
            "top_k": router.top_k,
            "hard_argmax_inference": False,
            "full_information_counterfactual_costs": False,
            "routing_temperature": router.routing_temperature,
            "straight_through_topk": router.straight_through_topk,
            "size_features": [],
            "oracle_available_at_inference": False,
            "mapping_label_available_at_inference": False,
        },
    )


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    expert_names = ("source", "shrink", "expand")
    project_root = Path(__file__).resolve().parents[3]
    assert_backbone_version(project_root)
    required = (
        args.source_checkpoint,
        args.specialist_checkpoint / "shrink",
        args.specialist_checkpoint / "expand",
        args.assignment_profile,
        args.size_profile,
        args.prior_config,
    )
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)
    if args.steps < 1 or args.grad_accum_steps < 1:
        raise ValueError("Training steps and gradient accumulation must be positive.")
    if args.crps_weight <= 0:
        raise ValueError("crps-weight must be positive.")
    if args.top_k > len(expert_names):
        raise ValueError("top-k cannot exceed the selected expert count.")
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    args.run_dir.mkdir(parents=True, exist_ok=args.resume)
    status_path = args.run_dir / "status.json"
    failure_path = args.run_dir / "failure_records.json"
    metrics_path = args.run_dir / "metrics.jsonl"
    size_profile = json.loads(args.size_profile.read_text(encoding="utf-8"))
    assignment_profile = json.loads(args.assignment_profile.read_text(encoding="utf-8"))
    source_hashes = frozen_file_hashes(
        args.source_checkpoint, args.specialist_checkpoint
    )
    config = {
        key: list(value)
        if isinstance(value, tuple)
        else str(value)
        if isinstance(value, Path)
        else value
        for key, value in vars(args).items()
    }
    config.update(
        {
            "format_version": 2,
            "method": TASK_EMBEDDING_TOP2_DIRECT_METHOD,
            "training_data": "synthetic_only",
            "real_data_used": False,
            "pseudo_expert_target": False,
            "route_kl": False,
            "training_objective": args.training_objective,
            "training_objective_detail": "mean_nll_plus_weighted_midpoint_crps_on_all_fresh_queries",
            "inference_action": f"top_{args.top_k}_probability_mixture",
            "query_specific_routing": False,
            "expert_names": list(expert_names),
            "source_role": "selectable_expert",
            "query_count_is_router_input": False,
            "router_input_schema": args.input_schema,
            "router_input_fields": ["tabpfn_final_query_embeddings"],
            "mapping_family_used_as_target": False,
            "frozen_file_hashes": source_hashes,
            "size_profile_sha256": sha256(args.size_profile),
        }
    )
    run_config_path = args.run_dir / "run_config.json"
    if run_config_path.exists():
        existing = json.loads(run_config_path.read_text(encoding="utf-8"))
        invariant_keys = (
            "method",
            "seed",
            "steps",
            "query_cycle",
            "nominal_query_size",
            "n_estimators",
            "grad_accum_steps",
            "learning_rate",
            "crps_weight",
            "training_objective",
            "size_dropout_probability",
            "top_k",
            "expert_set",
            "routing_temperature",
            "input_schema",
            "pooling_mode",
            "attention_pool_heads",
            "embedding_hidden",
            "token_hidden",
            "frozen_file_hashes",
            "size_profile_sha256",
        )
        if any((existing.get(key) != config.get(key) for key in invariant_keys)):
            raise RuntimeError(
                "Run configuration changed; refusing incompatible resume."
            )
        if not args.resume:
            raise FileExistsError(args.run_dir)
    else:
        write_json(run_config_path, config)
        write_json(failure_path, [])
    base = make_base_regressor(
        seed=args.seed, n_estimators=args.n_estimators, device=args.device
    )
    source_head = (
        load_head(args.source_checkpoint, args.device).requires_grad_(False).eval()
    )
    shrink_head = (
        load_head(args.specialist_checkpoint / "shrink", args.device)
        .requires_grad_(False)
        .eval()
    )
    expand_head = (
        load_head(args.specialist_checkpoint / "expand", args.device)
        .requires_grad_(False)
        .eval()
    )
    model = TabPFNEpiRegressor(
        base,
        epi_head=source_head,
        target_mode="residual_mean",
        residual_scale_mode="std",
    )
    train_streams = {
        query_size: GeneralDifficultyStream(
            base_seed=args.seed + 331000007 + 1000003 * query_size,
            prior_config=args.prior_config,
            split="train",
            query_size=args.nominal_query_size,
            query_pool_size=query_size,
        )
        for query_size in sorted(set(args.query_cycle))
    }
    validation_stream = GeneralDifficultyStream(
        base_seed=args.seed + 347000009,
        prior_config=args.prior_config,
        split="validation",
        query_size=args.eval_query_size,
    )
    router: DirectProperScoreTaskRouter | None = None
    optimizer: torch.optim.Optimizer | None = None
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
    backbone_before: str | None = None
    start_step = 0
    best_score = math.inf
    counts: Counter[str] = Counter()
    nonzero_grad_seen = False
    if args.resume:
        latest = json.loads(
            (args.run_dir / "latest_checkpoint.json").read_text(encoding="utf-8")
        )
        checkpoint = Path(latest["path"])
        router = load_router(checkpoint, args.device)
        optimizer = torch.optim.AdamW(
            router.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
        updates = max(math.ceil(args.steps / args.grad_accum_steps), 1)
        scheduler = warmup_cosine_scheduler(
            optimizer, total_updates=updates, warmup_fraction=args.warmup_fraction
        )
        state = torch.load(
            checkpoint / "training_state.pt", map_location="cpu", weights_only=False
        )
        payload = torch.load(
            checkpoint / "router.pt", map_location="cpu", weights_only=False
        )
        backbone_before = str(payload["training_config"]["backbone_sha256"])
        start_step = int(state["step"])
        best_score = float(state["best_score"])
        counts = Counter(
            {str(key): int(value) for key, value in state["counts"].items()}
        )
        nonzero_grad_seen = bool(state["nonzero_grad_seen"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng_state"])
        if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    started = time.time()
    try:
        for step in range(start_step + 1, args.steps + 1):
            query_size = int(args.query_cycle[(step - 1) % len(args.query_cycle)])
            generated = train_streams[query_size].sample(step)
            frozen = materialize_episode(
                model, generated.batch, estimator_seed=args.seed + 313 * step
            )
            if int(frozen.target_residual.numel()) != query_size:
                raise RuntimeError(
                    "Training query count differs from the fixed schedule."
                )
            current_backbone = backbone_sha256(base)
            if backbone_before is None:
                backbone_before = current_backbone
                config["backbone_sha256"] = backbone_before
                write_json(run_config_path, config)
            elif current_backbone != backbone_before:
                raise RuntimeError("Frozen TabPFN backbone hash changed.")
            criterion = base.znorm_space_bardist_
            logits = task_distributions(
                frozen=frozen,
                source_head=source_head,
                shrink_head=shrink_head,
                expand_head=expand_head,
            )
            inputs = direct_router_inputs(frozen)
            if router is None:
                router = DirectProperScoreTaskRouter(
                    embedding_dim=int(inputs["embeddings"].shape[-1]),
                    shape_dim=0,
                    size_mean=[0.0, 0.0, 0.0],
                    size_std=[1.0, 1.0, 1.0],
                    embedding_hidden=args.embedding_hidden,
                    token_hidden=args.token_hidden,
                    size_dropout_probability=0.0,
                    top_k=args.top_k,
                    routing_temperature=args.routing_temperature,
                    straight_through_topk=True,
                    pooling_mode=args.pooling_mode,
                    attention_pool_heads=args.attention_pool_heads,
                    input_schema=args.input_schema,
                    expert_names=expert_names,
                ).to(args.device)
                optimizer = torch.optim.AdamW(
                    router.parameters(),
                    lr=args.learning_rate,
                    weight_decay=args.weight_decay,
                )
                updates = max(math.ceil(args.steps / args.grad_accum_steps), 1)
                scheduler = warmup_cosine_scheduler(
                    optimizer,
                    total_updates=updates,
                    warmup_fraction=args.warmup_fraction,
                )
                optimizer.zero_grad(set_to_none=True)
                save_router(
                    args.run_dir / "initial",
                    router=router,
                    step=0,
                    role="initial",
                    config=config,
                    validation=None,
                )
            assert optimizer is not None and scheduler is not None
            router.train()
            route = router(**router_forward_inputs(router, inputs))
            expert_tuple = tuple((logits[name] for name in router.expert_names))
            mixed = mixture_logits(expert_tuple, route["weights"])
            target = frozen.target_residual
            nll = criterion(mixed, target).mean()
            crps = midpoint_crps(mixed, target, criterion)
            total = nll + args.crps_weight * crps
            if not torch.isfinite(total):
                raise FloatingPointError(f"Non-finite Router loss at step {step}.")
            (total / args.grad_accum_steps).backward()
            if any(
                (parameter.grad is not None for parameter in source_head.parameters())
            ):
                raise RuntimeError("Frozen Source head received gradients.")
            if any(
                (parameter.grad is not None for parameter in shrink_head.parameters())
            ):
                raise RuntimeError("Frozen Shrink head received gradients.")
            if any(
                (parameter.grad is not None for parameter in expand_head.parameters())
            ):
                raise RuntimeError("Frozen Expand head received gradients.")
            n_context = int(frozen.n_context)
            n_features = int(frozen.n_features)
            counts[f"query:{query_size}"] += 1
            counts[f"source:{generated.source_family}"] += 1
            counts[f"size:{size_bucket(n_context, n_features, size_profile)}"] += 1
            grad_norm: float | None = None
            if step % args.grad_accum_steps == 0 or step == args.steps:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        router.parameters(), args.max_grad_norm
                    ).item()
                )
                nonzero_grad_seen |= grad_norm > 0.0
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            if step == start_step + 1 or step % args.log_every == 0:
                with torch.no_grad():
                    direct_metrics = distribution_metrics_z(mixed, target, criterion)
                    source_metrics = distribution_metrics_z(
                        logits["source"], target, criterion
                    )
                weights = route["weights"].detach().cpu().tolist()
                dense_weights = route["dense_weights"].detach().cpu().tolist()
                weight_by_name = dict(zip(router.expert_names, weights, strict=True))
                dense_weight_by_name = dict(
                    zip(router.expert_names, dense_weights, strict=True)
                )
                dense_entropy = float(
                    -(
                        route["dense_weights"]
                        * route["dense_weights"].clamp_min(1e-12).log()
                    )
                    .sum()
                    .div(math.log(float(router.num_experts)))
                    .detach()
                    .item()
                )
                dropped = [
                    name
                    for name, weight in weight_by_name.items()
                    if float(weight) == 0.0
                ]
                payload = {
                    "kind": "train",
                    "step": step,
                    "steps": args.steps,
                    "query_size": query_size,
                    "total_loss": float(total.detach().item()),
                    "nll": float(nll.detach().item()),
                    "crps": float(crps.detach().item()),
                    "direct_wis_z": float(direct_metrics["wis_z"]),
                    "source_wis_z": float(source_metrics["wis_z"]),
                    "wis_delta_vs_source": float(
                        direct_metrics["wis_z"] - source_metrics["wis_z"]
                    ),
                    "grad_norm": grad_norm,
                    "router_weight_source": float(weight_by_name.get("source", 0.0)),
                    "router_weight_shrink": float(weight_by_name.get("shrink", 0.0)),
                    "router_weight_expand": float(weight_by_name.get("expand", 0.0)),
                    "router_dense_weight_source": float(
                        dense_weight_by_name.get("source", 0.0)
                    ),
                    "router_dense_weight_shrink": float(
                        dense_weight_by_name.get("shrink", 0.0)
                    ),
                    "router_dense_weight_expand": float(
                        dense_weight_by_name.get("expand", 0.0)
                    ),
                    "router_dense_weight_entropy": dense_entropy,
                    "router_dense_max_weight": float(max(dense_weights)),
                    "router_active_expert_count": int(route["active_expert_count"]),
                    "router_dropped_expert": dropped[0]
                    if len(dropped) == 1
                    else "none",
                    "router_active_experts": "+".join(
                        (
                            name
                            for name, weight in weight_by_name.items()
                            if float(weight) > 0.0
                        )
                    ),
                    "router_expert_names": list(router.expert_names),
                    "router_weight_entropy": float(
                        route["weight_entropy"].detach().item()
                    ),
                    "router_max_weight": float(max(weights)),
                    "normalized_size": route["normalized_size"].detach().cpu().tolist(),
                    "router_input_schema": router.input_schema,
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "elapsed_seconds": time.time() - started,
                    **generated.metadata(),
                }
                append_jsonl(metrics_path, payload)
                write_json(
                    status_path,
                    {
                        "status": "training",
                        "step": step,
                        "steps": args.steps,
                        "latest": payload,
                        "counts": dict(counts),
                        "nonzero_grad_seen": nonzero_grad_seen,
                    },
                )
            if args.eval_every > 0 and (
                step % args.eval_every == 0 or step == args.steps
            ):
                router.eval()
                validation, validation_rows = evaluate_direct_router(
                    model=model,
                    source_head=source_head,
                    shrink_head=shrink_head,
                    expand_head=expand_head,
                    router=router,
                    stream=validation_stream,
                    tasks=args.eval_tasks,
                    seed=args.seed + 359000021,
                    assignment_profile=assignment_profile,
                    size_profile=size_profile,
                )
                append_jsonl(
                    metrics_path, {"kind": "validation", "step": step, **validation}
                )
                validation_dir = args.run_dir / "validation" / f"step_{step:06d}"
                validation_dir.mkdir(parents=True, exist_ok=True)
                write_json(validation_dir / "summary.json", validation)
                write_rows(validation_dir / "raw_metrics.csv", validation_rows)
                if float(validation["selection_score"]) < best_score:
                    best_score = float(validation["selection_score"])
                    best_dir = args.run_dir / "best"
                    if best_dir.exists():
                        shutil.rmtree(best_dir)
                    save_router(
                        best_dir,
                        router=router,
                        step=step,
                        role="best",
                        config=config,
                        validation=validation,
                    )
            if step % args.checkpoint_every == 0 or step == args.steps:
                if backbone_before is None or backbone_sha256(base) != backbone_before:
                    raise RuntimeError(
                        "Frozen backbone hash changed before checkpoint."
                    )
                if (
                    frozen_file_hashes(
                        args.source_checkpoint, args.specialist_checkpoint
                    )
                    != source_hashes
                ):
                    raise RuntimeError("Frozen expert checkpoint hash changed.")
                checkpoint = args.run_dir / "checkpoints" / f"step_{step:06d}"
                save_router(
                    checkpoint,
                    router=router,
                    step=step,
                    role="checkpoint",
                    config=config,
                    validation=None,
                )
                torch.save(
                    {
                        "step": step,
                        "best_score": best_score,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "counts": dict(counts),
                        "nonzero_grad_seen": nonzero_grad_seen,
                        "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_state": torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available()
                        else None,
                    },
                    checkpoint / "training_state.pt",
                )
                write_json(
                    args.run_dir / "latest_checkpoint.json",
                    {
                        "path": str(checkpoint.resolve()),
                        "step": step,
                        "updated_at": time.time(),
                    },
                )
        assert router is not None and backbone_before is not None
        if not nonzero_grad_seen:
            raise RuntimeError("Router never received a nonzero gradient.")
        save_router(
            args.run_dir / "final",
            router=router,
            step=args.steps,
            role="final",
            config=config,
            validation=None,
        )
        if (
            frozen_file_hashes(args.source_checkpoint, args.specialist_checkpoint)
            != source_hashes
        ):
            raise RuntimeError("Frozen expert checkpoint hash changed after training.")
        if backbone_sha256(base) != backbone_before:
            raise RuntimeError("Frozen backbone hash changed after training.")
        router.eval()
        final_route = router(**router_forward_inputs(router, inputs))
        expected_active = min(router.top_k, router.num_experts)
        actual_active = int((final_route["weights"] > 0).sum().item())
        if actual_active != expected_active:
            raise RuntimeError("Final Router active expert count is inconsistent.")
        best_payload = torch.load(
            args.run_dir / "best/router.pt", map_location="cpu", weights_only=False
        )
        summary = {
            "status": "finished",
            "step": args.steps,
            "steps": args.steps,
            "best_step": int(best_payload["step"]),
            "best_selection_score": best_score,
            "best": best_payload["validation"],
            "router_parameters": parameter_count(router),
            "counts": dict(counts),
            "nonzero_grad_seen": nonzero_grad_seen,
            "backbone_sha256": backbone_before,
            "frozen_file_hashes": source_hashes,
            "frozen_files_unchanged": True,
            "expert_names": list(router.expert_names),
            "source_is_selectable": "source" in router.expert_names,
            "active_expert_count_verified": actual_active,
            "all_declared_experts_active": actual_active == router.num_experts,
            "elapsed_seconds": time.time() - started,
        }
        write_json(args.run_dir / "summary.json", summary)
        write_json(status_path, summary)
    except Exception as error:
        failure = {
            "step": int(locals().get("step", start_step)),
            "error_type": type(error).__name__,
            "error": str(error),
            "time": time.time(),
        }
        write_json(failure_path, [failure])
        write_json(
            status_path,
            {
                "status": "failed",
                "step": failure["step"],
                "steps": args.steps,
                "error_type": failure["error_type"],
                "error": failure["error"],
            },
        )
        raise


if __name__ == "__main__":
    main()
__all__ = ["load_router", "save_router"]
