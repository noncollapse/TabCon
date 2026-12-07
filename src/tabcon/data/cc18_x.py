"""Label-free OpenML-CC18 covariate cache used by SCM generator.

The cache deliberately persists only feature frames.  Task labels are discarded
immediately by the preparation script and never exposed by :class:`CC18XPool`.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

CC18Split = Literal["train", "validation", "audit"]


def cc18_split_for_task(task_id: int) -> CC18Split:
    """Return the preregistered 60/20/20 split for a task id."""
    digest = hashlib.sha256(f"openml-cc18:{int(task_id)}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 10
    if bucket < 6:
        return "train"
    if bucket < 8:
        return "validation"
    return "audit"


@dataclass(frozen=True)
class CC18Entry:
    task_id: int
    dataset_id: int
    dataset: str
    split: CC18Split
    rows: int
    features: int
    path: str
    sha256: str


class CC18XPool:
    """Lazy, bounded-memory reader for feature-only CC18 cache files."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        split: CC18Split,
        max_cached_frames: int = 4,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        manifest_path = self.cache_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Missing CC18-X manifest: {manifest_path}. "
                "Run -m tabcon.data.prepare_cc18 first."
            )
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if payload.get("labels_persisted") is not False:
            raise ValueError("CC18-X manifest must declare labels_persisted=false.")
        self.entries = tuple(
            CC18Entry(**row) for row in payload["entries"] if row["split"] == split
        )
        if not self.entries:
            raise ValueError(f"CC18-X cache contains no tasks for split={split!r}.")
        self.split = split
        self.max_cached_frames = max(1, int(max_cached_frames))
        self._frames: OrderedDict[int, pd.DataFrame] = OrderedDict()

    def _load(self, entry: CC18Entry) -> pd.DataFrame:
        if entry.task_id in self._frames:
            frame = self._frames.pop(entry.task_id)
            self._frames[entry.task_id] = frame
            return frame
        path = self.cache_dir / entry.path
        frame = pd.read_pickle(path)
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"Expected a DataFrame in {path}, got {type(frame)!r}.")
        if frame.shape != (entry.rows, entry.features):
            raise ValueError(
                f"Cached shape mismatch for task {entry.task_id}: "
                f"{frame.shape} != {(entry.rows, entry.features)}"
            )
        self._frames[entry.task_id] = frame
        while len(self._frames) > self.max_cached_frames:
            self._frames.popitem(last=False)
        return frame

    def sample(
        self,
        rng: np.random.Generator,
        *,
        n_rows: int,
        n_features: int,
    ) -> tuple[pd.DataFrame, CC18Entry]:
        eligible = [entry for entry in self.entries if entry.rows >= n_rows]
        candidates = eligible or list(self.entries)
        entry = candidates[int(rng.integers(0, len(candidates)))]
        frame = self._load(entry)
        replace = len(frame) < n_rows
        row_idx = rng.choice(len(frame), size=n_rows, replace=replace)
        n_take = min(n_features, frame.shape[1])
        col_idx = rng.choice(frame.shape[1], size=n_take, replace=False)
        sampled = frame.iloc[row_idx, np.sort(col_idx)].reset_index(drop=True).copy()
        return sampled, entry
