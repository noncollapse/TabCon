"""Download and persist feature-only OpenML-CC18 covariates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import openml

from tabcon.data.cc18_x import cc18_split_for_task


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suite-id", type=int, default=99)
    parser.add_argument("--max-rows", type=int, default=100_000)
    parser.add_argument("--max-features", type=int, default=5_000)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suite = openml.study.get_suite(args.suite_id)
    entries: list[dict[str, object]] = []
    exclusions: list[dict[str, object]] = []
    seen_datasets: set[int] = set()
    for task_id in sorted(suite.tasks):
        task = openml.tasks.get_task(task_id, download_splits=False)
        dataset = task.get_dataset()
        if dataset.dataset_id in seen_datasets:
            exclusions.append({"task_id": task_id, "reason": "duplicate_dataset"})
            continue
        X, labels, _categorical, _names = dataset.get_data(
            target=task.target_name,
            dataset_format="dataframe",
        )
        # Labels are intentionally discarded before any cache artifact is written.
        del labels
        if len(X) > args.max_rows or X.shape[1] > args.max_features:
            exclusions.append(
                {
                    "task_id": task_id,
                    "dataset": dataset.name,
                    "rows": len(X),
                    "features": X.shape[1],
                    "reason": "size_filter",
                }
            )
            continue
        seen_datasets.add(dataset.dataset_id)
        relative = Path("frames") / f"task_{task_id}_X.pkl"
        path = args.output_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        X.to_pickle(path)
        entries.append(
            {
                "task_id": int(task_id),
                "dataset_id": int(dataset.dataset_id),
                "dataset": dataset.name,
                "split": cc18_split_for_task(task_id),
                "rows": int(len(X)),
                "features": int(X.shape[1]),
                "path": str(relative),
                "sha256": file_sha256(path),
            }
        )
    manifest = {
        "format_version": 1,
        "suite_id": args.suite_id,
        "suite_name": suite.name,
        "labels_persisted": False,
        "split_rule": "sha256('openml-cc18:<task_id>') % 10; 0-5 train, 6-7 validation, 8-9 audit",
        "entries": entries,
        "exclusions": exclusions,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({"cached": len(entries), "excluded": len(exclusions)}, indent=2))


if __name__ == "__main__":
    main()
