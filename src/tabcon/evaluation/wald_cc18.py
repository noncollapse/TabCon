from __future__ import annotations
import argparse
import csv
import importlib
import math
import traceback
from pathlib import Path
from typing import Any
import numpy as np
from tabcon.data.cc18_x import CC18XPool
from tabcon.baselines.wald import (
    COVERAGES,
    METHODS,
    clean_rows,
    ensure_finite_rows,
    evaluate_batch,
    read_json,
    stable_seed,
    validate_paired_keys,
    write_csv_rows,
    write_json,
    write_status,
)

official = importlib.import_module("tabcon.evaluation.cc18")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--real-x-cache", type=Path, default=Path("data/cc18_x"))
    parser.add_argument("--seed", type=int, default=990001)
    parser.add_argument("--base-seed-offset", type=int, default=410000)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--oracle-repeats", type=int, default=3)
    parser.add_argument("--task-limit", type=int, default=None)
    parser.add_argument("--fold-limit", type=int, default=None)
    parser.add_argument("--oracle-repeat-limit", type=int, default=None)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--coverages", type=float, nargs="+", default=list(COVERAGES))
    parser.add_argument("--rff-features", type=int, default=64)
    parser.add_argument("--min-residual-df", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def coerce(value: str | None) -> Any:
    if value is None or value == "":
        return None
    if value in {"True", "False"}:
        return value == "True"
    try:
        number = float(value)
    except ValueError:
        return value
    if (
        math.isfinite(number)
        and number.is_integer()
        and all((marker not in value.lower() for marker in (".", "e")))
    ):
        return int(number)
    return number


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [
            {key: coerce(value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def group_key(row: dict[str, Any]) -> tuple[int, str, int, int]:
    return (
        int(row["task_id"]),
        str(row["dataset"]),
        int(row["fold"]),
        int(row["oracle_repeat"]),
    )


def completed_keys(
    rows: list[dict[str, Any]], methods: tuple[str, ...]
) -> set[tuple[int, str, int, int]]:
    grouped: dict[tuple[int, str, int, int], set[str]] = {}
    for row in rows:
        grouped.setdefault(group_key(row), set()).add(str(row["system"]))
    expected = set(methods)
    return {key for key, systems in grouped.items() if systems == expected}


def summarize_cc18(rows: list[dict[str, Any]]) -> dict[str, Any]:
    clean = clean_rows(rows)
    metric_names = sorted(
        {
            key
            for row in clean
            for key, value in row.items()
            if isinstance(value, (int, float, np.integer, np.floating))
            and key
            not in {
                "task_id",
                "fold",
                "oracle_repeat",
                "oracle_seed",
                "n_context",
                "n_query",
                "n_features",
            }
        }
    )
    output: dict[str, Any] = {
        "overall": {},
        "by_dataset": {},
        "overall_query_weighted": {},
    }
    methods = sorted({str(row["system"]) for row in clean})
    datasets = sorted({str(row["dataset"]) for row in clean})

    def aggregate(selected: list[dict[str, Any]]) -> dict[str, Any]:
        weights = np.asarray([float(row["n_query"]) for row in selected])
        total = float(np.sum(weights))
        result: dict[str, Any] = {"groups": len(selected), "n_query_total": int(total)}
        for metric in metric_names:
            values = [row.get(metric) for row in selected]
            if not values or any((value is None for value in values)):
                continue
            numeric = np.asarray(values, dtype=float)
            if np.all(np.isfinite(numeric)):
                result[metric] = float(np.sum(weights * numeric) / total)
        return result

    for method in methods:
        selected = [row for row in clean if row["system"] == method]
        if selected:
            output["overall"][method] = official.group_mean_intervals(selected)
            output["overall_query_weighted"][method] = aggregate(selected)
    for dataset in datasets:
        output["by_dataset"][dataset] = {}
        for method in methods:
            selected = [
                row
                for row in clean
                if row["dataset"] == dataset and row["system"] == method
            ]
            if selected:
                output["by_dataset"][dataset][method] = aggregate(selected)
    return output


# Keep the original import name for consumers of overall_query_weighted.
weighted_summary = summarize_cc18


def write_partial(
    output_dir: Path,
    rows: list[dict[str, Any]],
    run_config: dict[str, Any],
    methods: tuple[str, ...],
) -> None:
    ensure_finite_rows(rows)
    write_json(output_dir / "run_config.json", run_config)
    write_csv_rows(output_dir / "raw_metrics.partial.csv", rows)
    paired = validate_paired_keys(
        rows,
        key_fields=("task_id", "dataset", "fold", "oracle_repeat"),
        methods=methods,
    )
    write_json(output_dir / "paired_validation.partial.json", paired)
    write_json(output_dir / "summary.partial.json", summarize_cc18(rows))


def write_final(
    output_dir: Path,
    rows: list[dict[str, Any]],
    run_config: dict[str, Any],
    methods: tuple[str, ...],
    block: str = "wald_cc18_official_clean",
) -> None:
    ensure_finite_rows(rows)
    paired = validate_paired_keys(
        rows,
        key_fields=("task_id", "dataset", "fold", "oracle_repeat"),
        methods=methods,
    )
    if not paired["ok"]:
        raise RuntimeError(f"CC18 pairing failed: {paired['bad_examples'][:3]}")
    summary = summarize_cc18(rows)
    write_json(output_dir / "run_config.json", run_config)
    write_csv_rows(output_dir / "raw_metrics.csv", rows)
    write_json(output_dir / "paired_validation.json", paired)
    write_json(output_dir / "summary.json", summary)
    write_status(
        output_dir,
        block,
        "finished",
        rows=len(rows),
        groups=paired["groups"],
        paired=True,
    )


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    methods = tuple(args.methods)
    pool = CC18XPool(args.real_x_cache, split="audit")
    entries = official.selected_entries(pool, args.task_limit)
    fold_count = min(args.folds, args.fold_limit or args.folds)
    repeat_count = min(
        args.oracle_repeats, args.oracle_repeat_limit or args.oracle_repeats
    )
    total_groups = len(entries) * fold_count * repeat_count
    rows = read_csv_rows(output_dir / "raw_metrics.partial.csv") if args.resume else []
    done = completed_keys(rows, methods)
    completed = len(done)
    run_config = {
        "seed": args.seed,
        "base_seed": args.seed + args.base_seed_offset,
        "real_x_cache": str(args.real_x_cache),
        "real_x_split": "audit",
        "openml_official_folds": True,
        "folds": fold_count,
        "oracle_repeats": repeat_count,
        "task_limit": args.task_limit,
        "fold_limit": args.fold_limit,
        "oracle_repeat_limit": args.oracle_repeat_limit,
        "methods": list(methods),
        "coverages": list(args.coverages),
        "rff_features": args.rff_features,
        "min_residual_df": args.min_residual_df,
        "full_train_fold_context": True,
        "full_test_fold_query": True,
        "ci_target": "latent_conditional_mean_f",
        "observation_noise_added_to_interval": False,
    }
    write_status(
        output_dir,
        "wald_cc18_official_clean",
        "running",
        completed_groups=completed,
        total_groups=total_groups,
    )
    failures: list[dict[str, Any]] = read_json(output_dir / "failure_records.json", [])
    try:
        for entry in entries:
            frame = pool._load(entry)
            if frame.shape != (entry.rows, entry.features):
                raise ValueError(
                    f"Cached shape mismatch for task {entry.task_id}: {frame.shape} != {(entry.rows, entry.features)}"
                )
            numeric_view = official.deterministic_numeric_view(frame)
            for fold in range(fold_count):
                train_idx, test_idx = official.official_fold_indices(
                    entry.task_id, fold
                )
                official.validate_split(entry, train_idx, test_idx)
                prepared = None
                for oracle_repeat in range(repeat_count):
                    key = (entry.task_id, entry.dataset, fold, oracle_repeat)
                    if key in done:
                        continue
                    oracle_seed = (
                        args.seed
                        + args.base_seed_offset
                        + 1000003 * int(entry.task_id)
                        + 10007 * fold
                        + 101 * oracle_repeat
                    )
                    batch, metadata = official.build_official_batch(
                        frame=frame,
                        numeric_view=numeric_view,
                        entry=entry,
                        fold=fold,
                        oracle_repeat=oracle_repeat,
                        train_idx=train_idx,
                        test_idx=test_idx,
                        seed=oracle_seed,
                    )
                    results, prepared = evaluate_batch(
                        batch,
                        seed=stable_seed("cc18", entry.task_id, fold),
                        methods=methods,
                        coverages=args.coverages,
                        rff_features=args.rff_features,
                        min_residual_df=args.min_residual_df,
                        prepared=prepared,
                    )
                    for method, metrics in results.items():
                        rows.append(
                            {
                                **metadata,
                                "system": method,
                                **{
                                    metric: value
                                    for metric, value in metrics.items()
                                    if not metric.startswith("_")
                                },
                            }
                        )
                    done.add(key)
                    completed += 1
                    write_partial(output_dir, rows, run_config, methods)
                    write_status(
                        output_dir,
                        "wald_cc18_official_clean",
                        "running",
                        completed_groups=completed,
                        total_groups=total_groups,
                        current_dataset=entry.dataset,
                        current_task_id=entry.task_id,
                        current_fold=fold,
                        current_oracle_repeat=oracle_repeat,
                        rows=len(rows),
                    )
        write_final(output_dir, rows, run_config, methods)
    except BaseException as exc:
        failure = {
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "completed_groups": completed,
            "total_groups": total_groups,
            "rows": len(rows),
        }
        failures.append(failure)
        write_json(output_dir / "failure_records.json", failures)
        if rows:
            write_partial(output_dir, rows, run_config, methods)
        write_status(
            output_dir,
            "wald_cc18_official_clean",
            "failed",
            completed_groups=completed,
            total_groups=total_groups,
            rows=len(rows),
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise


if __name__ == "__main__":
    main()
