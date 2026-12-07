"""Warm-start the SFT router and train the final coverage/CVaR Top-2 policy."""

from __future__ import annotations
from tabcon.models.checkpoints import load_router
import argparse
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
from tabcon.models.residual import difficulty_from_target
from tabcon.training.constraints import (
    difficulty_bucket,
    interval_metrics_per_action,
)
from tabcon.training.reward import (
    HierarchicalCoverageCVaRController,
    validation_diagnostics as top2_cvar_validation_diagnostics,
)
from tabcon.training.policy import (
    batched_mixture_logits,
    leave_one_out_policy_loss,
    linear_exploration_sigma,
    sample_continuous_weights,
)
from tabcon.models.router import (
    mixture_logits,
    DirectProperScoreTaskRouter,
    TASK_EMBEDDING_TOP2_CVAR_METHOD,
    direct_router_inputs,
    model_config,
    router_forward_inputs,
)
from tabcon.training.validation import evaluate_direct_router, size_bucket
from tabcon.training.sft import append_jsonl, frozen_file_hashes, sha256, write_rows
from tabcon.models.specialists import (
    distribution_metrics_z,
    load_head,
    materialize_episode,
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

METHOD = TASK_EMBEDDING_TOP2_CVAR_METHOD


def parse_query_cycle(value: str) -> tuple[int, ...]:
    result = tuple((int(item.strip()) for item in value.split(",") if item.strip()))
    if not result or any((item < 32 for item in result)):
        raise argparse.ArgumentTypeError("Query cycle entries must be >=32.")
    return result


def parse_float_tuple(value: str) -> tuple[float, ...]:
    result = tuple((float(item.strip()) for item in value.split(",") if item.strip()))
    if len(result) != 4 or any(
        (not math.isfinite(item) or item < 0 for item in result)
    ):
        raise argparse.ArgumentTypeError("Expected four finite nonnegative values.")
    return result


def parse_three_float_tuple(value: str) -> tuple[float, ...]:
    result = tuple((float(item.strip()) for item in value.split(",") if item.strip()))
    if len(result) != 3 or any(
        (not math.isfinite(item) or item < 0 for item in result)
    ):
        raise argparse.ArgumentTypeError("Expected three finite nonnegative values.")
    return result


def parse_int_tuple(value: str) -> tuple[int, ...]:
    result = tuple(
        sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    )
    if any((item < 1 for item in result)):
        raise argparse.ArgumentTypeError("Milestone steps must be positive integers.")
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
    parser.add_argument("--query-cycle", type=parse_query_cycle, default=(256,))
    parser.add_argument("--nominal-query-size", type=int, default=256)
    parser.add_argument("--n-estimators", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--warmup-fraction", type=float, default=0.05)
    parser.add_argument("--embedding-hidden", type=int, default=96)
    parser.add_argument("--token-hidden", type=int, default=96)
    parser.add_argument("--policy-samples", type=int, default=16)
    parser.add_argument("--exploration-sigma-start", type=float, default=1.5)
    parser.add_argument("--exploration-sigma-end", type=float, default=0.15)
    parser.add_argument("--initial-router-checkpoint", type=Path, required=True)
    parser.add_argument("--attention-pool-heads", type=int, default=4)
    parser.add_argument("--difficulty-calibration", type=Path)
    parser.add_argument(
        "--coverage-tolerances",
        type=parse_float_tuple,
        default=(0.02, 0.015, 0.01, 0.005),
    )
    parser.add_argument(
        "--tail-tolerances", type=parse_float_tuple, default=(0.01, 0.008, 0.006, 0.004)
    )
    parser.add_argument(
        "--length-weights", type=parse_float_tuple, default=(0.1, 0.2, 0.3, 0.4)
    )
    parser.add_argument("--dual-learning-rate", type=float, default=0.05)
    parser.add_argument("--dual-ema-decay", type=float, default=0.98)
    parser.add_argument("--dual-max", type=float, default=100.0)
    parser.add_argument("--initial-dual", type=float, default=1.0)
    parser.add_argument("--constrained-wis-weight", type=float, default=0.25)
    parser.add_argument("--no-regret-tolerance", type=float, default=0.0)
    parser.add_argument("--cvar-alpha", type=float, default=0.8)
    parser.add_argument("--cvar-weight", type=float, default=1.0)
    parser.add_argument("--cvar-threshold-learning-rate", type=float, default=0.01)
    parser.add_argument("--initial-cvar-threshold", type=float, default=0.02)
    parser.add_argument("--ordinary-widening-weight", type=float, default=1.0)
    parser.add_argument(
        "--ordinary-length-budgets",
        type=parse_three_float_tuple,
        default=(0.0, 0.03, 0.25),
    )
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=2500)
    parser.add_argument("--eval-tasks", type=int, default=192)
    parser.add_argument("--eval-query-size", type=int, default=256)
    parser.add_argument("--checkpoint-every", type=int, default=2500)
    parser.add_argument("--milestone-steps", type=parse_int_tuple, default=())
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.set_defaults(
        **{
            "input_schema": "embedding_attention_task_v1",
            "pooling_mode": "attention",
            "expert_set": "source_shrink_expand",
            "top_k": 2,
            "size_dropout_probability": 0.0,
            "training_objective": "hierarchical_cvar_top2",
            "protocol_variant": "warm_from_direct",
        }
    )
    return parser.parse_args()


def save_router(
    target: Path,
    *,
    router: DirectProperScoreTaskRouter,
    step: int,
    role: str,
    config: dict[str, Any],
    validation: dict[str, Any] | None,
) -> None:
    method = str(config.get("method", METHOD))
    target.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 3,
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
            "format_version": 3,
            "method": method,
            "step": int(step),
            "role": role,
            "experts": list(router.expert_names),
            "source_role": "selectable_expert",
            "action_space": "continuous_logits_projected_to_exact_top2_simplex",
            "policy": f"logistic_normal_relative_to_{router.expert_names[0]}",
            "inference_action": "deterministic_top2_renormalized_softmax_of_mean_logits",
            "mixture": "probability_space_on_common_residual_support",
            "routing_scope": "task_level_only",
            "training_objective": config.get(
                "training_objective", "hierarchical_multilevel_coverage_task_cvar_selective_widening_reward"
            ),
            "pseudo_expert_target": False,
            "route_kl": False,
            "top_k": router.top_k,
            "hard_expert_selection": False,
            "discrete_action_grid": False,
            "entropy_regularization": False,
            "oracle_available_at_inference": False,
            "mapping_label_available_at_inference": False,
            "router_input_schema": router.input_schema,
            "router_inputs": ["tabpfn_final_query_embeddings"],
        },
    )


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
    if any((step > args.steps for step in args.milestone_steps)):
        raise ValueError("Milestone steps cannot exceed total training steps.")
    if args.policy_samples < 2 or args.policy_samples % 2:
        raise ValueError("policy-samples must be an even integer >=2.")
    if args.exploration_sigma_start <= 0 or args.exploration_sigma_end <= 0:
        raise ValueError("Exploration sigma must remain positive.")
    if args.top_k > len(expert_names):
        raise ValueError("top-k cannot exceed the selected expert count.")
    if args.difficulty_calibration is None:
        raise ValueError("Constrained objectives need --difficulty-calibration.")
    if not args.difficulty_calibration.is_file():
        raise FileNotFoundError(args.difficulty_calibration)
    if sum(args.length_weights) <= 0:
        raise ValueError("length-weights must have positive total mass.")
    if not 0.0 <= args.dual_ema_decay < 1.0:
        raise ValueError("dual-ema-decay must lie in [0, 1).")
    if args.dual_learning_rate <= 0 or args.dual_max <= 0:
        raise ValueError("Dual learning rate and maximum must be positive.")
    if args.initial_dual < 0 or args.constrained_wis_weight < 0:
        raise ValueError("Initial dual and constrained WIS weight must be nonnegative.")
    if not 0.0 <= args.cvar_alpha < 1.0:
        raise ValueError("cvar-alpha must lie in [0, 1).")
    if args.cvar_weight < 0 or args.cvar_threshold_learning_rate <= 0:
        raise ValueError("Invalid CVaR settings.")
    if args.ordinary_widening_weight < 0:
        raise ValueError("ordinary-widening-weight must be nonnegative.")
    if not (args.initial_router_checkpoint / "router.pt").is_file():
        raise FileNotFoundError(args.initial_router_checkpoint / "router.pt")
    if args.initial_router_checkpoint is None:
        raise ValueError("warm_from_direct requires --initial-router-checkpoint.")
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    args.run_dir.mkdir(parents=True, exist_ok=args.resume)
    status_path = args.run_dir / "status.json"
    failure_path = args.run_dir / "failure_records.json"
    metrics_path = args.run_dir / "metrics.jsonl"
    manifest_path = args.run_dir / "episode_manifest.jsonl"
    size_profile = json.loads(args.size_profile.read_text(encoding="utf-8"))
    assignment_profile = json.loads(args.assignment_profile.read_text(encoding="utf-8"))
    difficulty_calibration = (
        json.loads(args.difficulty_calibration.read_text(encoding="utf-8"))
        if args.difficulty_calibration is not None
        else None
    )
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
            "format_version": 3,
            "method": TASK_EMBEDDING_TOP2_CVAR_METHOD,
            "training_data": "synthetic_only_mixture_generator_online_fresh_tasks",
            "real_data_used": False,
            "expert_names": list(expert_names),
            "source_role": "selectable_expert",
            "action_space": "continuous_logistic_normal_projected_to_exact_top2_simplex",
            "training_objective": "hierarchical_multilevel_coverage_task_cvar_selective_widening_reward",
            "reward_baseline": "leave_one_out_same_task_actions_plus_source_normalization",
            "policy_distribution": "antithetic_logistic_normal",
            "policy_gradient": "score_function_reinforce",
            "pseudo_expert_target": False,
            "discrete_action_grid": False,
            "hard_expert_selection": False,
            "top_k": args.top_k,
            "exactly_two_nonzero_weights": args.top_k == 2 and len(expert_names) >= 2,
            "entropy_regularization": False,
            "query_specific_routing": False,
            "query_count_is_router_input": False,
            "router_input_schema": args.input_schema,
            "router_input_fields": ["tabpfn_final_query_embeddings"],
            "warm_start_state_loaded": "router_parameters_only",
            "warm_start_state_reset": [
                "optimizer",
                "scheduler",
                "dual",
                "cvar_eta",
                "exploration_sigma",
            ],
            "mapping_family_used_as_target": False,
            "frozen_file_hashes": source_hashes,
            "size_profile_sha256": sha256(args.size_profile),
            "initial_router_checkpoint_sha256": sha256(
                args.initial_router_checkpoint / "router.pt"
            ),
            "difficulty_calibration_sha256": sha256(args.difficulty_calibration)
            if args.difficulty_calibration is not None
            else None,
            "constraint_scopes": [
                "global",
                "oracle_difficulty_low",
                "oracle_difficulty_middle",
                "oracle_difficulty_high",
            ],
            "source_regret_dual": None,
            "signed_slack_bonus": None,
            "hierarchy_aggregation": None,
            "generator_family_used_as_router_input_or_target": False,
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
            "policy_samples",
            "exploration_sigma_start",
            "exploration_sigma_end",
            "initial_router_checkpoint_sha256",
            "input_schema",
            "pooling_mode",
            "attention_pool_heads",
            "embedding_hidden",
            "token_hidden",
            "protocol_variant",
            "milestone_steps",
            "training_objective",
            "top_k",
            "expert_set",
            "coverage_tolerances",
            "tail_tolerances",
            "length_weights",
            "dual_learning_rate",
            "dual_ema_decay",
            "dual_max",
            "initial_dual",
            "constrained_wis_weight",
            "no_regret_tolerance",
            "cvar_alpha",
            "cvar_weight",
            "cvar_threshold_learning_rate",
            "initial_cvar_threshold",
            "cvar_softness",
            "ordinary_widening_weight",
            "ordinary_length_budgets",
            "widening_penalty_floor",
            "global_scope_weight",
            "frozen_file_hashes",
            "size_profile_sha256",
            "difficulty_calibration_sha256",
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
            base_seed=args.seed + 401000019 + 1000003 * query_size,
            prior_config=args.prior_config,
            split="train",
            query_size=args.nominal_query_size,
            query_pool_size=query_size,
        )
        for query_size in sorted(set(args.query_cycle))
    }
    validation_stream = GeneralDifficultyStream(
        base_seed=args.seed + 409000033,
        prior_config=args.prior_config,
        split="validation",
        query_size=args.eval_query_size,
    )
    controller: HierarchicalCoverageCVaRController
    controller = HierarchicalCoverageCVaRController(
        coverage_tolerances=args.coverage_tolerances,
        tail_tolerances=args.tail_tolerances,
        length_weights=args.length_weights,
        dual_learning_rate=args.dual_learning_rate,
        ema_decay=args.dual_ema_decay,
        dual_max=args.dual_max,
        initial_dual=args.initial_dual,
        wis_weight=args.constrained_wis_weight,
        no_regret_tolerance=args.no_regret_tolerance,
        cvar_alpha=args.cvar_alpha,
        cvar_weight=args.cvar_weight,
        cvar_threshold_learning_rate=args.cvar_threshold_learning_rate,
        initial_cvar_threshold=args.initial_cvar_threshold,
        ordinary_widening_weight=args.ordinary_widening_weight,
        ordinary_length_budgets=args.ordinary_length_budgets,
    )
    router: DirectProperScoreTaskRouter | None = None
    optimizer: torch.optim.Optimizer | None = None
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
    backbone_before: str | None = None
    start_step = 0
    best_score = math.inf
    best_selection_key = (math.inf,) * 6
    counts: Counter[str] = Counter()
    nonzero_grad_seen = False
    milestone_best_keys = {
        int(milestone): (math.inf,) * 6 for milestone in args.milestone_steps
    }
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
        best_selection_key = tuple(
            (
                float(value)
                for value in state.get(
                    "best_selection_key", (math.inf,) * 5 + (best_score,)
                )
            )
        )
        counts = Counter(
            {str(key): int(value) for key, value in state["counts"].items()}
        )
        nonzero_grad_seen = bool(state["nonzero_grad_seen"])
        milestone_best_keys = {
            int(milestone): tuple((float(value) for value in values))
            for milestone, values in state.get(
                "milestone_best_keys", milestone_best_keys
            ).items()
        }
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if "dual_controller" not in state:
            raise RuntimeError("Constrained resume is missing dual controller state.")
        controller.load_state_dict(state["dual_controller"])
        torch.set_rng_state(state["torch_rng_state"])
        if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    started = time.time()
    try:
        for step in range(start_step + 1, args.steps + 1):
            query_size = int(args.query_cycle[(step - 1) % len(args.query_cycle)])
            generated = train_streams[query_size].sample(step)
            frozen = materialize_episode(
                model, generated.batch, estimator_seed=args.seed + 419 * step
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
                router = load_router(args.initial_router_checkpoint, args.device)
                if router.embedding_dim != int(inputs["embeddings"].shape[-1]):
                    raise RuntimeError("Warm-start Router embedding dimension changed.")
                if router.shape_dim != 0 or router.size_dropout_probability != 0.0:
                    raise RuntimeError(
                        "Warm-start embedding Router contains forbidden explicit inputs."
                    )
                if (
                    router.pooling_mode != args.pooling_mode
                    or router.attention_pool_heads != args.attention_pool_heads
                ):
                    raise RuntimeError("Warm-start attention architecture changed.")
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
            sigma = linear_exploration_sigma(
                step,
                args.steps,
                start=args.exploration_sigma_start,
                end=args.exploration_sigma_end,
            )
            policy = sample_continuous_weights(
                route["logits"],
                sample_count=args.policy_samples,
                exploration_sigma=sigma,
                top_k=args.top_k,
            )
            sampled_active = (policy.weights > 0).sum(dim=-1)
            deterministic_active = int((route["weights"] > 0).sum().item())
            if not bool((sampled_active == 2).all()) or deterministic_active != 2:
                raise RuntimeError("Policy produced an action with invalid support.")
            expert_tuple = tuple((logits[name] for name in router.expert_names))
            oracle_bucket = "unstratified"
            difficulty_payload: dict[str, float] = {}
            if difficulty_calibration is None:
                raise RuntimeError("Constrained training lost difficulty calibration.")
            difficulty = difficulty_from_target(frozen.target_residual)
            oracle_bucket = difficulty_bucket(
                float(difficulty.score.detach().item()), difficulty_calibration
            )
            difficulty_payload = difficulty.as_dict()
            with torch.no_grad():
                action_mixed = batched_mixture_logits(
                    expert_tuple, policy.weights.detach()
                )
                reward_components: dict[str, float] = {}
                action_interval = interval_metrics_per_action(
                    action_mixed,
                    frozen.target_residual,
                    criterion,
                    length_weights=args.length_weights,
                )
                source_interval = interval_metrics_per_action(
                    logits["source"],
                    frozen.target_residual,
                    criterion,
                    length_weights=args.length_weights,
                )
                action_wis = action_interval.wis
                source_wis = source_interval.wis.squeeze(0)
                reward, reward_components = controller.reward(
                    action_interval, source_interval, bucket=oracle_bucket
                )
            policy_loss, advantage = leave_one_out_policy_loss(policy.log_prob, reward)
            if not torch.isfinite(policy_loss) or not torch.isfinite(reward).all():
                raise FloatingPointError(
                    f"Non-finite continuous policy signal at step {step}."
                )
            (policy_loss / args.grad_accum_steps).backward()
            for name, frozen_module in (
                ("Source", source_head),
                ("Shrink", shrink_head),
                ("Expand", expand_head),
            ):
                if any(
                    (
                        parameter.grad is not None
                        for parameter in frozen_module.parameters()
                    )
                ):
                    raise RuntimeError(f"Frozen {name} head received gradients.")
            dual_observation: dict[str, Any] = {}
            with torch.no_grad():
                deterministic_for_dual = mixture_logits(expert_tuple, route["weights"])
                deterministic_interval = interval_metrics_per_action(
                    deterministic_for_dual,
                    frozen.target_residual,
                    criterion,
                    length_weights=args.length_weights,
                )
                dual_observation = controller.observe(
                    deterministic_interval, source_interval, bucket=oracle_bucket
                )
            n_context = int(frozen.n_context)
            n_features = int(frozen.n_features)
            counts[f"query:{query_size}"] += 1
            counts[f"source:{generated.source_family}"] += 1
            counts[f"size:{size_bucket(n_context, n_features, size_profile)}"] += 1
            counts[f"oracle_difficulty:{oracle_bucket}"] += 1
            append_jsonl(
                manifest_path,
                {
                    "step": step,
                    "task_seed": generated.seed,
                    "query_size": query_size,
                    "n_context": n_context,
                    "n_features": n_features,
                    "oracle_difficulty_bucket": oracle_bucket,
                    **difficulty_payload,
                    **generated.metadata(),
                },
            )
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
                    deterministic_mixed = mixture_logits(expert_tuple, route["weights"])
                    deterministic_metrics = distribution_metrics_z(
                        deterministic_mixed, frozen.target_residual, criterion
                    )
                    source_metrics = distribution_metrics_z(
                        logits["source"], frozen.target_residual, criterion
                    )
                weights = route["weights"].detach().cpu().tolist()
                sampled_weight_mean = policy.weights.detach().mean(dim=0).cpu().tolist()
                sampled_weight_std = (
                    policy.weights.detach().std(dim=0, unbiased=False).cpu().tolist()
                )
                sampled_dense_weight_mean = (
                    policy.dense_weights.detach().mean(dim=0).cpu().tolist()
                )
                sampled_dense_weight_std = (
                    policy.dense_weights.detach()
                    .std(dim=0, unbiased=False)
                    .cpu()
                    .tolist()
                )
                weight_by_name = dict(zip(router.expert_names, weights, strict=True))
                sampled_mean_by_name = dict(
                    zip(router.expert_names, sampled_weight_mean, strict=True)
                )
                sampled_std_by_name = dict(
                    zip(router.expert_names, sampled_weight_std, strict=True)
                )
                sampled_dense_mean_by_name = dict(
                    zip(router.expert_names, sampled_dense_weight_mean, strict=True)
                )
                sampled_dense_std_by_name = dict(
                    zip(router.expert_names, sampled_dense_weight_std, strict=True)
                )
                dropped = [
                    name
                    for name, weight in weight_by_name.items()
                    if float(weight) == 0.0
                ]
                constraint_payload: dict[str, Any] = {}
                dual_state = controller.state_dict()
                constraint_payload = {
                    "oracle_difficulty_bucket": oracle_bucket,
                    **difficulty_payload,
                    **reward_components,
                    "dual_global": dual_state["duals"]["global"],
                    "dual_bucket": dual_state["duals"][oracle_bucket],
                    "constraint_ema_global": dual_state["ema"]["global"],
                    "constraint_ema_bucket": dual_state["ema"][oracle_bucket],
                    "dual_observation": dual_observation,
                    "deterministic_lower_miss_50": float(
                        deterministic_interval.lower_miss[0, 0].item()
                    ),
                    "deterministic_lower_miss_80": float(
                        deterministic_interval.lower_miss[0, 1].item()
                    ),
                    "deterministic_lower_miss_90": float(
                        deterministic_interval.lower_miss[0, 2].item()
                    ),
                    "deterministic_lower_miss_95": float(
                        deterministic_interval.lower_miss[0, 3].item()
                    ),
                    "deterministic_upper_miss_50": float(
                        deterministic_interval.upper_miss[0, 0].item()
                    ),
                    "deterministic_upper_miss_80": float(
                        deterministic_interval.upper_miss[0, 1].item()
                    ),
                    "deterministic_upper_miss_90": float(
                        deterministic_interval.upper_miss[0, 2].item()
                    ),
                    "deterministic_upper_miss_95": float(
                        deterministic_interval.upper_miss[0, 3].item()
                    ),
                }
                constraint_payload.update(
                    {
                        "cvar_eta_global": dual_state["cvar_eta"]["global"],
                        "cvar_eta_bucket": dual_state["cvar_eta"][oracle_bucket],
                        "cvar_ema_global": dual_state["cvar_ema"]["global"],
                        "cvar_ema_bucket": dual_state["cvar_ema"][oracle_bucket],
                        "ordinary_length_budget": dual_state["ordinary_length_budgets"][
                            oracle_bucket
                        ],
                    }
                )
                payload = {
                    "kind": "train",
                    "step": step,
                    "steps": args.steps,
                    "query_size": query_size,
                    "policy_loss": float(policy_loss.detach().item()),
                    "exploration_sigma": sigma,
                    "reward_mean": float(reward.mean().item()),
                    "reward_std": float(reward.std(unbiased=False).item()),
                    "reward_min": float(reward.min().item()),
                    "reward_max": float(reward.max().item()),
                    "advantage_std": float(advantage.std(unbiased=False).item()),
                    "population_fitness_std": float(
                        action_wis.std(unbiased=False).item()
                    ),
                    "sampled_wis_mean": float(action_wis.mean().item()),
                    "sampled_wis_min": float(action_wis.min().item()),
                    "source_wis_z": float(source_wis.item()),
                    "deterministic_wis_z": float(deterministic_metrics["wis_z"]),
                    "deterministic_reward_vs_source": float(
                        (source_metrics["wis_z"] - deterministic_metrics["wis_z"])
                        / max(abs(source_metrics["wis_z"]), 1e-08)
                    ),
                    "deterministic_coverage_50": float(
                        deterministic_metrics["coverage_50"]
                    ),
                    "deterministic_coverage_80": float(
                        deterministic_metrics["coverage_80"]
                    ),
                    "deterministic_coverage_90": float(
                        deterministic_metrics["coverage_90"]
                    ),
                    "deterministic_coverage_95": float(
                        deterministic_metrics["coverage_95"]
                    ),
                    "deterministic_length_95_z": float(
                        deterministic_metrics["length_95_z"]
                    ),
                    "grad_norm": grad_norm,
                    "router_weight_source": float(weight_by_name.get("source", 0.0)),
                    "router_weight_shrink": float(weight_by_name.get("shrink", 0.0)),
                    "router_weight_expand": float(weight_by_name.get("expand", 0.0)),
                    "router_weight_entropy": float(
                        route["weight_entropy"].detach().item()
                    ),
                    "router_active_expert_count": int(route["active_expert_count"]),
                    "router_input_schema": router.input_schema,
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
                    "sampled_weight_source_mean": float(
                        sampled_mean_by_name.get("source", 0.0)
                    ),
                    "sampled_weight_shrink_mean": float(
                        sampled_mean_by_name.get("shrink", 0.0)
                    ),
                    "sampled_weight_expand_mean": float(
                        sampled_mean_by_name.get("expand", 0.0)
                    ),
                    "sampled_weight_source_std": float(
                        sampled_std_by_name.get("source", 0.0)
                    ),
                    "sampled_weight_shrink_std": float(
                        sampled_std_by_name.get("shrink", 0.0)
                    ),
                    "sampled_weight_expand_std": float(
                        sampled_std_by_name.get("expand", 0.0)
                    ),
                    "sampled_dense_weight_source_mean": float(
                        sampled_dense_mean_by_name.get("source", 0.0)
                    ),
                    "sampled_dense_weight_shrink_mean": float(
                        sampled_dense_mean_by_name.get("shrink", 0.0)
                    ),
                    "sampled_dense_weight_expand_mean": float(
                        sampled_dense_mean_by_name.get("expand", 0.0)
                    ),
                    "sampled_dense_weight_source_std": float(
                        sampled_dense_std_by_name.get("source", 0.0)
                    ),
                    "sampled_dense_weight_shrink_std": float(
                        sampled_dense_std_by_name.get("shrink", 0.0)
                    ),
                    "sampled_dense_weight_expand_std": float(
                        sampled_dense_std_by_name.get("expand", 0.0)
                    ),
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "elapsed_seconds": time.time() - started,
                    **constraint_payload,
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
                    seed=args.seed + 421000039,
                    assignment_profile=assignment_profile,
                    size_profile=size_profile,
                    difficulty_calibration=difficulty_calibration,
                )
                selection_score = float(validation["systems"]["direct_router"]["wis_z"])
                selection_key, selection_diagnostics = top2_cvar_validation_diagnostics(
                    validation,
                    validation_rows,
                    coverage_tolerances=args.coverage_tolerances,
                    no_regret_tolerance=args.no_regret_tolerance,
                    cvar_alpha=args.cvar_alpha,
                    ordinary_length_budgets=args.ordinary_length_budgets,
                )
                validation["hierarchical_cvar_selection"] = selection_diagnostics
                validation["constraint_selection_key"] = list(selection_key)
                validation["constraint_feasible"] = selection_key[0] == 0.0
                append_jsonl(
                    metrics_path, {"kind": "validation", "step": step, **validation}
                )
                validation_dir = args.run_dir / "validation" / f"step_{step:06d}"
                validation_dir.mkdir(parents=True, exist_ok=True)
                write_json(validation_dir / "summary.json", validation)
                write_rows(validation_dir / "raw_metrics.csv", validation_rows)
                improved = selection_key < best_selection_key
                if improved:
                    best_score = selection_score
                    best_selection_key = selection_key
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
                for milestone in args.milestone_steps:
                    milestone = int(milestone)
                    if step > milestone:
                        continue
                    if selection_key >= milestone_best_keys[milestone]:
                        continue
                    milestone_best_keys[milestone] = selection_key
                    milestone_best = (
                        args.run_dir
                        / "milestones"
                        / f"through_step_{milestone:06d}"
                        / "best"
                    )
                    if milestone_best.exists():
                        shutil.rmtree(milestone_best)
                    save_router(
                        milestone_best,
                        router=router,
                        step=step,
                        role=f"best_through_step_{milestone}",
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
                        "best_selection_key": list(best_selection_key),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "dual_controller": controller.state_dict(),
                        "counts": dict(counts),
                        "nonzero_grad_seen": nonzero_grad_seen,
                        "milestone_best_keys": {
                            str(milestone): list(values)
                            for milestone, values in milestone_best_keys.items()
                        },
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
        if int((final_route["weights"] > 0).sum().item()) != 2:
            raise RuntimeError("Final Router violates the required two-expert support.")
        best_payload = torch.load(
            args.run_dir / "best/router.pt", map_location="cpu", weights_only=False
        )
        summary = {
            "status": "finished",
            "step": args.steps,
            "steps": args.steps,
            "best_step": int(best_payload["step"]),
            "best_selection_score_wis": best_score,
            "best_selection_key": list(best_selection_key),
            "best": best_payload["validation"],
            "router_parameters": parameter_count(router),
            "counts": dict(counts),
            "nonzero_grad_seen": nonzero_grad_seen,
            "backbone_sha256": backbone_before,
            "frozen_file_hashes": source_hashes,
            "frozen_files_unchanged": True,
            "top_k": router.top_k,
            "exact_top2_verified": args.top_k == 2,
            "expert_names": list(router.expert_names),
            "source_is_selectable": "source" in router.expert_names,
            "all_declared_experts_active": int(
                (final_route["weights"] > 0).sum().item()
            )
            == router.num_experts,
            "controller_state": controller.state_dict(),
            "elapsed_seconds": time.time() - started,
            "milestones": {
                str(milestone): {
                    "best_selection_key": list(milestone_best_keys[milestone]),
                    "checkpoint": str(
                        (
                            args.run_dir
                            / "milestones"
                            / f"through_step_{milestone:06d}"
                            / "best"
                        ).resolve()
                    ),
                }
                for milestone in args.milestone_steps
            },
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
