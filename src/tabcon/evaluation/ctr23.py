"""Evaluate frozen interval methods on the full official CTR23 CatBoost designs."""

import argparse
from pathlib import Path

import numpy as np
import torch

from tabcon.baselines import wald
from tabcon.baselines.amp import amp_mean_draws_from_tabpfn
from tabcon.data.prepare_ctr23 import TASKS
from tabcon.evaluation import cc18, common, wald_cc18
from tabcon.evaluation.shared_executor import (
    build_evaluator,
    global_quantiles_from_outputs,
    native_quantiles_from_outputs,
    tabcon_quantiles_from_outputs,
)
from tabcon.models.epihead import EpiRegressorBatch, iter_aligned_embeddings

QUANTILES = (0.025, 0.5, 0.975)
SHARED = ("Native", "Global", "TabCon")


def use_full_context(base):
    base.ignore_pretraining_limits = True
    base.inference_config = {"SUBSAMPLE_SAMPLES": None}


def check_full_context(base):
    if base.inference_config_.SUBSAMPLE_SAMPLES is not None or any(
        getattr(cfg, "subsample_indices", None) is not None
        for cfg in base.ensemble_configs_
    ):
        raise RuntimeError("CTR23 requires every official training row")


@torch.inference_mode()
def shared_quantiles(batch, registry, device, n_estimators, methods):
    evaluator = build_evaluator(
        registry, device=device, n_estimators=n_estimators, seed=0
    )
    base = evaluator.model.base_regressor
    use_full_context(base)
    evaluator._fit_and_load(batch)
    check_full_context(base)
    outputs = list(iter_aligned_embeddings(base, batch.X_query_raw))
    results = {}
    if "Native" in methods:
        results["Native"] = native_quantiles_from_outputs(evaluator, outputs, QUANTILES)
    if "Global" in methods:
        results["Global"] = global_quantiles_from_outputs(evaluator, outputs, QUANTILES)
    if "TabCon" in methods:
        results["TabCon"], _, _ = tabcon_quantiles_from_outputs(
            evaluator, batch, outputs, QUANTILES
        )
    return results


def amp_quantiles(batch, seed, device, n_estimators):
    base = common.make_base(device=device, n_estimators=n_estimators, seed=seed)
    use_full_context(base)
    base.fit(batch.X_context_raw, batch.y_context_noisy_raw)
    check_full_context(base)
    with torch.inference_mode():
        draws = amp_mean_draws_from_tabpfn(
            base,
            batch.X_query_raw,
            n_context=len(batch.y_context_noisy_raw),
            n_features=batch.X_context_raw.shape[1],
            seed=seed,
            b_chains=common.AMP_B,
            n_forward=common.AMP_N,
            rho=common.AMP_RHO,
            grid_size=common.AMP_GRID_SIZE,
        )
    return {q: np.quantile(draws, q, axis=0) for q in QUANTILES}


def evaluate_task(task_id, args):
    path = args.cache_dir / f"{task_id}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run python -m tabcon.data.prepare_ctr23 --output-dir {args.cache_dir}"
        )
    with np.load(path, allow_pickle=False) as design:
        if int(design["task_id"]) != task_id:
            raise ValueError(f"Wrong task ID in {path}")
        xc, yc, xq, truth = (design[k] for k in ("xc", "yc", "xq", "truth"))
        noise = str(design["noise_regime"].item())
    batch = EpiRegressorBatch(xc, yc, xq, np.zeros(len(xq), dtype=np.float32))
    seed = (1000000 + task_id * 10000) % (2**32 - 1)
    estimates = {}
    diagnostics = {}
    classical = [m for m in args.methods if m in wald.METHODS]
    for method in classical:
        design = wald.PreparedWaldDesign.prepare(
            method, xc, xq, seed=wald.stable_seed(seed, method)
        )
        estimates[method], diagnostics[method] = design.fit_predict(
            yc, coverages=(0.95,)
        )
    if set(SHARED).intersection(args.methods):
        estimates.update(
            shared_quantiles(
                batch,
                common.read_json(args.selected_systems),
                args.device,
                args.n_estimators,
                args.methods,
            )
        )
    if "AMP" in args.methods:
        estimates["AMP"] = amp_quantiles(
            batch, seed + 13579, args.device, args.n_estimators
        )
    metadata = dict(
        suite="ctr23",
        dataset=TASKS[task_id],
        task_id=task_id,
        fold=0,
        oracle_repeat=0,
        target_regime="catboost",
        noise_regime=noise,
        n_context=len(yc),
        n_query=len(truth),
        n_features=xc.shape[1],
    )
    rows = []
    levels = common.quantile_levels((0.95,))
    for method, qs in estimates.items():
        # Shared output levels are literal 0.025/0.975, while Wald uses (1-c)/2.
        quantiles = dict(zip(levels, (qs[min(qs)], qs[0.5], qs[max(qs)]), strict=True))
        common.validate_interval(truth, quantiles[levels[0]], quantiles[levels[-1]])
        if method in diagnostics:
            metrics = wald.metrics_from_quantiles(quantiles, truth, coverages=(0.95,))
            rows.append(
                dict(**metadata, system=method, **metrics, **diagnostics[method])
            )
        else:
            metrics = common.metrics_from_quantiles(quantiles, truth, coverages=(0.95,))
            rows.append(
                cc18.row_from_metrics(
                    metadata={**metadata, "_target": truth},
                    system=method,
                    metrics={**metrics, "_quantiles": quantiles},
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/ctr23"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--selected-systems", type=Path, default=Path("configs/tabcon.json")
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-estimators", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=(*SHARED, "AMP", *wald.METHODS),
        default=(*SHARED, "AMP"),
    )
    parser.add_argument(
        "--task-ids", type=int, nargs="+", choices=TASKS, default=list(TASKS)
    )
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    common.set_telemetry_off()
    methods = tuple(args.methods)
    only_wald = all(m in wald.METHODS for m in methods)
    block = "wald_ctr23" if only_wald else "ctr23"
    common.write_status(args.output_dir, block, "running")
    rows = []
    for task_id in dict.fromkeys(args.task_ids):
        rows.extend(evaluate_task(task_id, args))
        print(f"Completed {TASKS[task_id]} ({task_id})", flush=True)
    run_config = dict(
        task_ids=list(dict.fromkeys(args.task_ids)),
        fold=0,
        oracle_repeats=1,
        coverages=[0.95],
        methods=methods,
        n_estimators=args.n_estimators,
        device=args.device,
        cache_dir=str(args.cache_dir),
        selected_systems=str(args.selected_systems),
    )
    writer = wald_cc18.write_final if only_wald else cc18.write_outputs
    writer(
        args.output_dir, rows=rows, methods=methods, run_config=run_config, block=block
    )


if __name__ == "__main__":
    main()
