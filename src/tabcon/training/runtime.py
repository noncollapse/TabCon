"""Training I/O, frozen-checkpoint verification and backbone construction."""

from __future__ import annotations
import hashlib, json, os
from pathlib import Path
from typing import Any, Mapping
import numpy as np
import torch
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion


def assert_backbone_version(project_root: Path) -> None:
    """Require the fixed public backbone version; no vendored import paths."""
    from importlib.metadata import version

    if version("tabpfn") != "8.0.8":
        raise RuntimeError("Install the pinned TabPFN dependency from pyproject.toml.")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    os.replace(temporary, path)


def append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(payload), sort_keys=True, default=str) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_hashes(path: Path) -> dict[str, str]:
    return {
        str(item.resolve()): sha256_file(item)
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def make_base_regressor(
    *, seed: int, n_estimators: int, device: str
) -> TabPFNRegressor:
    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V3,
        n_estimators=int(n_estimators),
        auto_scale_n_estimators=False,
        device=device,
        fit_mode="fit_preprocessors",
        inference_precision="autocast" if device != "cpu" else torch.float32,
        show_progress_bar=False,
        random_state=int(seed),
    )


def save_sidecar(
    output_dir: Path, *, state: Mapping[str, torch.Tensor], metadata: Mapping[str, Any]
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {key: value.detach().cpu() for key, value in state.items()},
        output_dir / "epi_head.pt",
    )
    write_json(
        output_dir / "epi_config.json",
        {
            "format_version": 1,
            "target_mode": "residual_mean",
            "residual_scale_mode": "std",
            "center": "native_mean",
            "residual_coordinate": "context_y_std_z",
            "head_support": "common_z_residual",
            **dict(metadata),
        },
    )


def json_safe_metadata(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe_metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe_metadata(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value
