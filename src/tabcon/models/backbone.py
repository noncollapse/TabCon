"""Small runtime helpers that keep all model inference inside official TabPFN."""

from __future__ import annotations
import torch
from tabpfn.constants import ModelVersion
from tabpfn.base import RegressorModelSpecs
from tabpfn.regressor import TabPFNRegressor


def reuse_loaded_model_specs(regressor: TabPFNRegressor) -> None:
    """Make repeated fits reuse the already loaded official checkpoint modules."""
    specs = [
        RegressorModelSpecs(
            model=model,
            architecture_config=config,
            inference_config=regressor.inference_config_,
            norm_criterion=regressor.znorm_space_bardist_,
        )
        for model, config in zip(regressor.models_, regressor.configs_, strict=True)
    ]
    regressor.model_path = specs[0] if len(specs) == 1 else specs


def make_base(*, device: str, n_estimators: int, seed: int) -> TabPFNRegressor:
    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V3,
        n_estimators=n_estimators,
        auto_scale_n_estimators=False,
        device=device,
        fit_mode="fit_preprocessors",
        inference_precision="autocast" if device != "cpu" else torch.float32,
        show_progress_bar=False,
        random_state=seed,
    )
