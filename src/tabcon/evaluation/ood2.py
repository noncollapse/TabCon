"""Fixed-query evaluation on five held-out OOD2 function families."""

import argparse
from pathlib import Path

import numpy as np
from tabcon.baselines import wald
from tabcon.data.ood2 import POOL, QUERIES, mechanism_episode, mechanism_families
from tabcon.evaluation import common, synthetic, wald_synthetic
from tabcon.metrics import central_interval_score
from tabcon.evaluation.synthetic import sampled_context_batch

COVERAGES = (0.90, 0.95, 0.99)
NEURAL = ("TabCon", "Native", "AMP", "Bootstrap")


def sample_context(episode, repeat):
    rng = np.random.default_rng(episode.seed + 9000000 + repeat)
    size = int(rng.choice([32, 64, 128, 256]))
    return sampled_context_batch(
        episode.batch, query_index=slice(0, QUERIES), context_size=size, rng=rng
    )


def query_rows(mechanism, family, system, truth, contexts):
    """Score each fixed query across repeated context draws."""
    rows = [
        dict(
            suite="ood2",
            mechanism=mechanism,
            family=family,
            system=system,
            query_index=i,
        )
        for i in range(len(truth))
    ]
    for coverage in COVERAGES:
        tail = (1 - coverage) / 2
        lower = np.stack([qs[tail] for qs in contexts]).astype(float)
        upper = np.stack([qs[1 - tail] for qs in contexts]).astype(float)
        hit_rate = ((lower <= truth) & (truth <= upper)).mean(axis=0)
        length = (upper - lower).mean(axis=0)
        suffix = round(100 * coverage)
        for i, row in enumerate(rows):
            row[f"conditional_coverage_{suffix}"] = float(hit_rate[i])
            row[f"conditional_abs_cov_error_{suffix}"] = float(
                abs(hit_rate[i] - coverage)
            )
            row[f"mean_length_{suffix}"] = float(length[i])
            row[f"mean_interval_score_{suffix}"] = central_interval_score(
                lower[:, i], upper[:, i], truth[i], coverage
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--selected-systems", type=Path, default=Path("configs/tabcon.json")
    )
    parser.add_argument(
        "--methods", nargs="+", choices=(*NEURAL, *wald.METHODS), default=NEURAL
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-estimators", type=int, default=8)
    parser.add_argument("--bootstrap-repeats", type=int, default=50)
    parser.add_argument("--mechanisms", type=int, default=32)
    parser.add_argument("--contexts", type=int, default=64)
    args = parser.parse_args()
    if not 1 <= args.mechanisms <= 32 or not 1 <= args.contexts <= 64:
        parser.error("Choose 1–32 mechanisms and 1–64 contexts")
    common.set_telemetry_off()
    neural = [m for m in args.methods if m in NEURAL]
    classical = [m for m in args.methods if m in wald.METHODS]
    if neural:
        evaluators = common.build_evaluators(
            common.read_json(args.selected_systems),
            device=args.device,
            n_estimators=args.n_estimators,
            seed=880002,
            methods=neural,
        )
    output_dir = args.output_dir / "conditional_on_x"
    block = "ood2_conditional_on_x" if neural else "wald_ood2_conditional_on_x"
    common.write_status(output_dir, block, "running")
    rows, per_x = [], []
    for index, family in enumerate(mechanism_families()[: args.mechanisms]):
        episode = mechanism_episode(index, family)
        contexts = {method: [] for method in args.methods}
        for repeat in range(args.contexts):
            batch = sample_context(episode, repeat)
            result = {}
            if neural:
                result.update(
                    common.evaluate_batch_methods(
                        batch,
                        evaluators,
                        methods=neural,
                        device=args.device,
                        bootstrap_repeats=args.bootstrap_repeats,
                        bootstrap_n_estimators=args.n_estimators,
                        bootstrap_seed=episode.seed + 600000000 + repeat,
                        amp_n_estimators=args.n_estimators,
                        amp_seed=episode.seed + 900000000 + repeat,
                        include_nll=False,
                        coverages=COVERAGES,
                    )
                )
            if classical:
                seed = wald.stable_seed(
                    "synthetic_conditional",
                    "heldout_function_conditional_x",
                    episode.seed,
                    repeat,
                )
                estimates, _ = wald.evaluate_batch(
                    batch, seed=seed, methods=classical, coverages=COVERAGES
                )
                result.update(estimates)
            for method, metrics in result.items():
                qs = metrics["_quantiles"]
                for coverage in COVERAGES:
                    tail = (1 - coverage) / 2
                    common.validate_interval(
                        batch.f_query_oracle_raw, qs[tail], qs[1 - tail]
                    )
                contexts[method].append(qs)
                rows.append(
                    dict(
                        suite="ood2",
                        mechanism=index,
                        family=family,
                        system=method,
                        context_repeat=repeat,
                        context_size=len(batch.y_context_noisy_raw),
                        episode_seed=episode.seed,
                        n_context=len(batch.y_context_noisy_raw),
                        n_query=QUERIES,
                        n_features=batch.X_query_raw.shape[1],
                        **{k: v for k, v in metrics.items() if not k.startswith("_")},
                    )
                )
        for method, draws in contexts.items():
            per_x.extend(
                query_rows(
                    index, family, method, episode.batch.f_query_oracle_raw, draws
                )
            )
        print(
            f"Completed OOD2 mechanism {index + 1}/{args.mechanisms} ({family})",
            flush=True,
        )
    wald.write_csv_rows(output_dir / "per_x_metrics.csv", per_x)
    per_x_summary = {}
    for methods, summarize in (
        (neural, synthetic.summarize_per_x),
        (classical, wald_synthetic.summarize_per_x),
    ):
        if methods:
            selected = [r for r in per_x if r["system"] in methods]
            per_x_summary.update(summarize(selected, list(COVERAGES))["ood2"])
    wald.write_json(output_dir / "per_x_summary.json", {"ood2": per_x_summary})
    # The Wald writer accepts the full set of neural and classical method names.
    wald.write_block_outputs(
        output_dir,
        block=block,
        rows=rows,
        key_fields=("suite", "mechanism", "context_repeat"),
        group_fields=("suite",),
        run_config=dict(
            mechanisms=args.mechanisms,
            queries_per_mechanism=QUERIES,
            contexts_per_query=args.contexts,
            conditional_pool_context=POOL,
            context_choices=[32, 64, 128, 256],
            methods=args.methods,
            coverages=COVERAGES,
            bootstrap_repeats=args.bootstrap_repeats,
            n_estimators=args.n_estimators,
            device=args.device,
            selected_systems=str(args.selected_systems),
        ),
        methods=args.methods,
    )


if __name__ == "__main__":
    main()
