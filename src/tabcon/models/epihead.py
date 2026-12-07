"""Latent-mean uncertainty head for a frozen TabPFN v3 regressor.

This module deliberately reuses the fitted regressor's preprocessing, target
normalisation, ensemble configurations, bar support, and inverse-CDF decoder.
Only the parallel output projection is trainable.
"""

#  Copyright (c) Prior Labs GmbH 2026.

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from sklearn.base import check_is_fitted
from torch import nn

from tabpfn.architectures.base.bar_distribution import FullSupportBarDistribution
from tabpfn.base import RegressorModelSpecs
from tabpfn.preprocessing import RegressorEnsembleConfig
from tabpfn.preprocessing.clean import fix_dtypes
from tabpfn.preprocessing.datamodel import FeatureModality
from tabpfn.regressor import TabPFNRegressor
from tabpfn.utils import transform_borders_one, translate_probs_across_borders
from tabpfn.validation import ensure_compatible_predict_input_sklearn

TargetMode = Literal["residual_mean"]
ResidualScaleMode = Literal["std"]


@dataclasses.dataclass(frozen=True)
class EpiRegressorBatch:
    """One PFN-style episode with separate noisy context and oracle query targets."""

    X_context_raw: np.ndarray
    y_context_noisy_raw: np.ndarray
    X_query_raw: np.ndarray
    f_query_oracle_raw: np.ndarray

    def __post_init__(self) -> None:
        if self.X_context_raw.ndim != 2 or self.X_query_raw.ndim != 2:
            raise ValueError("Context and query features must be rank-2 arrays.")
        if self.X_context_raw.shape[1] != self.X_query_raw.shape[1]:
            raise ValueError("Context and query must have the same feature count.")
        if self.y_context_noisy_raw.shape != (self.X_context_raw.shape[0],):
            raise ValueError("Noisy context targets must align with context rows.")
        if self.f_query_oracle_raw.shape != (self.X_query_raw.shape[0],):
            raise ValueError("Oracle targets must align with query rows.")

    def oracle_in_fitted_coordinate(
        self,
        regressor: TabPFNRegressor,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        """Map oracle f to the exact z-normalised coordinate fitted on noisy y."""
        check_is_fitted(regressor)
        mean = float(regressor.y_train_mean_)
        std = max(float(regressor.y_train_std_), 1e-20)
        values = (self.f_query_oracle_raw - mean) / std
        return torch.as_tensor(values, dtype=torch.float32, device=device)


@dataclasses.dataclass(frozen=True)
class EpiEstimatorOutput:
    """Embedding and support metadata from one aligned estimator forward."""

    embedding: torch.Tensor
    native_logits: torch.Tensor
    borders: torch.Tensor
    logit_cancel_mask: torch.Tensor | None
    config: RegressorEnsembleConfig


class EpiHead(nn.Module):
    """Parallel decoder with the same architecture as the native v3 projection."""

    def __init__(self, projection: nn.Module) -> None:
        super().__init__()
        self.projection = projection

    @classmethod
    def from_native_projection(
        cls,
        native_projection: nn.Module,
        *,
        copy_weights: bool = True,
    ) -> EpiHead:
        projection = copy.deepcopy(native_projection)
        if not copy_weights:
            for module in projection.modules():
                reset = getattr(module, "reset_parameters", None)
                if callable(reset):
                    reset()
        projection.requires_grad_(True)
        return cls(projection)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.projection(embedding)


def _normalise_executor_config(config: Any) -> RegressorEnsembleConfig:
    if isinstance(config, list) and len(config) == 1:
        config = config[0]
    if not isinstance(config, RegressorEnsembleConfig):
        raise TypeError(f"Expected RegressorEnsembleConfig, got {type(config)!r}.")
    return config


def _squeeze_query_logits(logits: torch.Tensor) -> torch.Tensor:
    """Return query logits as ``(n_query, n_bars)`` for the single-task path."""
    if logits.dim() == 3 and logits.shape[1] == 1:
        logits = logits.squeeze(1)
    if logits.dim() != 2:
        raise ValueError(
            f"Expected query logits with rank 2, got {tuple(logits.shape)}."
        )
    return logits


def iter_aligned_embeddings(
    regressor: TabPFNRegressor,
    X: np.ndarray,
) -> Iterator[EpiEstimatorOutput]:
    """Yield embeddings and transformed borders from the same estimator call.

    The public ``get_embeddings`` helper converts tensors to NumPy and does not
    return the matching target-transform borders. This function keeps the tensor
    path and applies the same border construction used by regression prediction.
    """
    check_is_fitted(regressor)
    X_checked = ensure_compatible_predict_input_sklearn(X, regressor)
    cat_indices = regressor.inferred_feature_schema_.indices_for(
        FeatureModality.CATEGORICAL
    )
    X_checked = fix_dtypes(X_checked, cat_indices=cat_indices)
    X_checked = regressor.ordinal_encoder_.transform(X_checked)

    standard_borders = regressor.znorm_space_bardist_.borders.detach().cpu().numpy()
    for output, raw_config in regressor.executor_.iter_outputs(
        X_checked,
        autocast=regressor.use_autocast_,
        task_type="regression",
        only_return_standard_out=False,
    ):
        if not isinstance(output, dict):
            raise TypeError(
                "TabPFN v3 embedding path must return an output dictionary."
            )
        config = _normalise_executor_config(raw_config)
        mask_np: np.ndarray | None = None
        if config.target_transform is None:
            borders_np = standard_borders.copy()
        else:
            mask_np, _descending, borders_np = transform_borders_one(
                standard_borders,
                target_transform=config.target_transform,
                repair_nan_borders_after_transform=(
                    regressor.inference_config_.FIX_NAN_BORDERS_AFTER_TARGET_TRANSFORM
                ),
            )

        embedding = output["test_embeddings"].squeeze(1).detach().clone()
        native_logits = _squeeze_query_logits(output["standard"]).detach().clone()
        borders = torch.as_tensor(
            np.asarray(borders_np).copy(),
            dtype=embedding.dtype,
            device=embedding.device,
        )
        mask = (
            torch.as_tensor(mask_np.copy(), dtype=torch.bool, device=embedding.device)
            if mask_np is not None
            else None
        )
        yield EpiEstimatorOutput(
            embedding=embedding,
            native_logits=native_logits,
            borders=borders,
            logit_cancel_mask=mask,
            config=config,
        )


class TabPFNEpiRegressor:
    """Composition wrapper adding latent-mean decoding to a frozen v3 regressor."""

    def __init__(
        self,
        base_regressor: TabPFNRegressor,
        epi_head: EpiHead | None = None,
        *,
        target_mode: TargetMode = "residual_mean",
        residual_scale_mode: ResidualScaleMode = "std",
        residual_scale_min: float = 1e-20,
        residual_scale_max: float | None = None,
    ) -> None:
        if target_mode != "residual_mean":
            raise ValueError(f"Unknown target_mode={target_mode!r}.")
        if residual_scale_mode != "std":
            raise ValueError(f"Unknown residual_scale_mode={residual_scale_mode!r}.")
        self.base_regressor = base_regressor
        self.epi_head = epi_head
        self.target_mode: TargetMode = target_mode
        self.residual_scale_mode: ResidualScaleMode = residual_scale_mode
        self.residual_scale_min = float(residual_scale_min)
        self.residual_scale_max = (
            None if residual_scale_max is None else float(residual_scale_max)
        )
        self._residual_raw_scale: float | None = None
        self._last_y_context_raw: np.ndarray | None = None
        model_path = getattr(base_regressor, "model_path", None)
        self._model_specs_cached = isinstance(model_path, RegressorModelSpecs) or (
            isinstance(model_path, list)
            and bool(model_path)
            and all(isinstance(item, RegressorModelSpecs) for item in model_path)
        )

    @property
    def device(self) -> torch.device:
        if not hasattr(self.base_regressor, "devices_"):
            raise RuntimeError("Fit one context episode before requesting the device.")
        return self.base_regressor.devices_[0]

    def fit_context(self, batch: EpiRegressorBatch) -> TabPFNEpiRegressor:
        self.base_regressor.fit(batch.X_context_raw, batch.y_context_noisy_raw)
        if getattr(self.base_regressor, "is_constant_target_", False):
            raise ValueError(
                "EpiHead training does not support constant context targets."
            )
        self._last_y_context_raw = batch.y_context_noisy_raw.copy()
        self._residual_raw_scale = self._compute_residual_raw_scale(
            batch.y_context_noisy_raw
        )
        if self.epi_head is None:
            model = self.base_regressor.models_[0]
            native_projection = getattr(model, "output_projection", None)
            if native_projection is None:
                raise TypeError("EpiHead requires a TabPFN v3 regression architecture.")
            self.epi_head = EpiHead.from_native_projection(native_projection)
        for backbone in self.base_regressor.models_:
            backbone.requires_grad_(False)
            backbone.eval()
        self._cache_loaded_model_specs()
        self.epi_head.to(self.device)
        return self

    def _compute_residual_raw_scale(self, y_context_raw: np.ndarray) -> float:
        std_scale = float(getattr(self.base_regressor, "y_train_std_", np.nan))
        if not np.isfinite(std_scale) or std_scale <= 0:
            std_scale = float(np.nanstd(y_context_raw))
        scale = std_scale
        scale = max(scale, self.residual_scale_min)
        if self.residual_scale_max is not None:
            scale = min(scale, self.residual_scale_max)
        return float(max(scale, 1e-20))

    def residual_raw_scale(self) -> float:
        if self._residual_raw_scale is not None:
            return self._residual_raw_scale
        scale = float(getattr(self.base_regressor, "y_train_std_", 1.0))
        scale = max(scale, self.residual_scale_min, 1e-20)
        if self.residual_scale_max is not None:
            scale = min(scale, self.residual_scale_max)
        return float(max(scale, 1e-20))

    def _cache_loaded_model_specs(self) -> None:
        """Reuse loaded v3 module objects across online episodes."""
        if self._model_specs_cached:
            return
        specs = [
            RegressorModelSpecs(
                model=model,
                architecture_config=config,
                inference_config=self.base_regressor.inference_config_,
                norm_criterion=self.base_regressor.znorm_space_bardist_,
            )
            for model, config in zip(
                self.base_regressor.models_,
                self.base_regressor.configs_,
                strict=True,
            )
        ]
        self.base_regressor.model_path = specs[0] if len(specs) == 1 else specs
        self._model_specs_cached = True

    def _head_logits_for_output(
        self,
        estimator_output: EpiEstimatorOutput,
    ) -> torch.Tensor:
        if self.epi_head is None:
            raise RuntimeError("EpiHead has not been initialized or loaded.")
        head_parameter = next(self.epi_head.parameters())
        embedding = estimator_output.embedding.to(
            device=self.device,
            dtype=head_parameter.dtype,
        )
        return self.epi_head(embedding)

    def _native_probs_for_output(
        self,
        estimator_output: EpiEstimatorOutput,
    ) -> torch.Tensor:
        """Decode the frozen native output into common z-normalised probabilities."""
        common_borders = self.base_regressor.znorm_space_bardist_.borders.to(
            self.device
        )
        logits = estimator_output.native_logits.to(self.device).float()
        if self.base_regressor.softmax_temperature != 1:
            logits = logits / self.base_regressor.softmax_temperature
        if estimator_output.logit_cancel_mask is not None:
            logits = logits.masked_fill(
                estimator_output.logit_cancel_mask.to(logits.device),
                float("-inf"),
            )
        return translate_probs_across_borders(
            logits,
            frm=estimator_output.borders.to(logits.device),
            to=common_borders.to(logits.device),
        )

    def native_common_logits(self, X_query: np.ndarray) -> torch.Tensor:
        """Return frozen TabPFN predictive logits in the common z target support."""
        accumulated: torch.Tensor | None = None
        count = 0
        for estimator_output in iter_aligned_embeddings(self.base_regressor, X_query):
            probs = self._native_probs_for_output(estimator_output)
            contribution = (
                probs.clamp_min(1e-12).log()
                if self.base_regressor.average_before_softmax
                else probs
            )
            accumulated = (
                contribution if accumulated is None else accumulated + contribution
            )
            count += 1
        if accumulated is None or count == 0:
            raise RuntimeError("TabPFN executor returned no ensemble outputs.")
        if self.base_regressor.average_before_softmax:
            probs = (accumulated / count).softmax(dim=-1)
        else:
            probs = accumulated / count
        return probs.clamp_min(1e-12).log()

    def native_mean_raw(self, X_query: np.ndarray) -> torch.Tensor:
        """Native TabPFN predictive mean in raw target units."""
        logits = self.native_common_logits(X_query)
        return self.base_regressor.raw_space_bardist_.mean(logits)


    def _residual_logits_and_native_mean(
        self,
        X_query: np.ndarray,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Decode residual-head logits and native mean from one executor pass."""
        if self.epi_head is None:
            raise RuntimeError("EpiHead has not been initialized or loaded.")
        head_probabilities: list[torch.Tensor] = []
        native_accumulated: torch.Tensor | None = None
        count = 0
        for estimator_output in iter_aligned_embeddings(self.base_regressor, X_query):
            head_logits = self._head_logits_for_output(estimator_output)
            head_probabilities.append(head_logits.softmax(dim=-1))
            native_probs = self._native_probs_for_output(estimator_output)
            native_contribution = (
                native_probs.clamp_min(1e-12).log()
                if self.base_regressor.average_before_softmax
                else native_probs
            )
            native_accumulated = (
                native_contribution
                if native_accumulated is None
                else native_accumulated + native_contribution
            )
            count += 1
        if not head_probabilities or native_accumulated is None or count == 0:
            raise RuntimeError("TabPFN executor returned no ensemble outputs.")
        if self.base_regressor.average_before_softmax:
            native_probs = (native_accumulated / count).softmax(dim=-1)
        else:
            native_probs = native_accumulated / count
        native_logits = native_probs.clamp_min(1e-12).log()
        native_mean = self.base_regressor.raw_space_bardist_.mean(native_logits)
        head_logits = [
            probability.clamp_min(1e-12).log() for probability in head_probabilities
        ]
        return head_logits, native_mean


    def estimator_common_logits(self, X_query: np.ndarray) -> list[torch.Tensor]:
        """Decode every estimator into the shared z-normalised bar support."""
        if self.epi_head is None:
            raise RuntimeError("EpiHead has not been initialized or loaded.")
        probabilities: list[torch.Tensor] = []
        for estimator_output in iter_aligned_embeddings(self.base_regressor, X_query):
            logits = self._head_logits_for_output(estimator_output)
            probabilities.append(logits.softmax(dim=-1))
        if not probabilities:
            raise RuntimeError("TabPFN executor returned no ensemble outputs.")
        return [probability.clamp_min(1e-12).log() for probability in probabilities]

    def common_logits(self, X_query: np.ndarray) -> torch.Tensor:
        """Decode and aggregate EpiHead probabilities in common z-normalised bins."""
        estimator_logits = self.estimator_common_logits(X_query)
        probabilities = [logits.exp() for logits in estimator_logits]
        mean_probability = torch.stack(probabilities, dim=0).mean(dim=0)
        return mean_probability.clamp_min(1e-12).log()

    def _residual_target(
        self,
        batch: EpiRegressorBatch,
        native_mean_raw: torch.Tensor,
    ) -> torch.Tensor:
        raw_scale = self.residual_raw_scale()
        target_raw = torch.as_tensor(
            batch.f_query_oracle_raw,
            dtype=native_mean_raw.dtype,
            device=native_mean_raw.device,
        )
        return (target_raw - native_mean_raw) / raw_scale

    def _residual_common_loss_inputs(
        self,
        batch: EpiRegressorBatch,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits_per_estimator, native_mean = self._residual_logits_and_native_mean(
            batch.X_query_raw
        )
        probabilities = [logits.exp() for logits in logits_per_estimator]
        logits = torch.stack(probabilities, dim=0).mean(dim=0).clamp_min(1e-12).log()
        native_mean = native_mean.to(logits.device)
        target = self._residual_target(batch, native_mean)
        return logits, target


    def oracle_nll(
        self,
        batch: EpiRegressorBatch,
        *,
        ensemble_loss: str = "mixture",
    ) -> torch.Tensor:
        if ensemble_loss == "mixture":
            logits, target = self._residual_common_loss_inputs(batch)
            return self.base_regressor.znorm_space_bardist_(logits, target).mean()
        if ensemble_loss == "estimator_wise":
            logits_per_estimator, native_mean = (
                self._residual_logits_and_native_mean(batch.X_query_raw)
            )
            native_mean = native_mean.to(logits_per_estimator[0].device)
            target = self._residual_target(batch, native_mean)
            return torch.stack(
                [
                    self.base_regressor.znorm_space_bardist_(logits, target).mean()
                    for logits in logits_per_estimator
                ]
            ).mean()
        raise ValueError(f"Unknown ensemble_loss={ensemble_loss!r}.")

    def raw_oracle_nll(self, batch: EpiRegressorBatch) -> torch.Tensor:
        logits, target = self._residual_common_loss_inputs(batch)
        raw_scale = self.residual_raw_scale()
        return self.base_regressor.znorm_space_bardist_(
            logits, target
        ).mean() + np.log(raw_scale)

    def predict_f_distribution(self, X_query: np.ndarray) -> dict[str, Any]:
        logits_per_estimator, native_mean = self._residual_logits_and_native_mean(
            X_query
        )
        probabilities = [logits.exp() for logits in logits_per_estimator]
        logits = (
            torch.stack(probabilities, dim=0).mean(dim=0).clamp_min(1e-12).log()
        )
        return {
            "logits": logits,
            "criterion": self.base_regressor.znorm_space_bardist_,
            "native_mean_raw": native_mean,
            "raw_scale": self.residual_raw_scale(),
        }


    def predict_f_quantiles(
        self,
        X_query: np.ndarray,
        quantiles: Sequence[float],
        *,
        residual_scale_multiplier: float = 1.0,
    ) -> dict[float, np.ndarray]:
        logits_per_estimator, native_mean = self._residual_logits_and_native_mean(
            X_query
        )
        probabilities = [logits.exp() for logits in logits_per_estimator]
        logits = (
            torch.stack(probabilities, dim=0).mean(dim=0).clamp_min(1e-12).log()
        )
        criterion_z: FullSupportBarDistribution = (
            self.base_regressor.znorm_space_bardist_
        )
        raw_scale = self.residual_raw_scale() * float(residual_scale_multiplier)
        return {
            float(q): (native_mean + raw_scale * criterion_z.icdf(logits, float(q)))
            .detach()
            .cpu()
            .numpy()
            for q in quantiles
        }

    def save_sidecar(self, directory: str | Path, metadata: dict[str, Any]) -> None:
        if self.epi_head is None:
            raise RuntimeError("Cannot save an uninitialized EpiHead.")
        output_dir = Path(directory)
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.epi_head.state_dict(), output_dir / "epi_head.pt")
        config = dict(metadata)
        config.setdefault("format_version", 1)
        config.setdefault("target_mode", self.target_mode)
        config.setdefault("residual_scale_mode", self.residual_scale_mode)
        config.setdefault("residual_scale_min", self.residual_scale_min)
        config.setdefault("residual_scale_max", self.residual_scale_max)
        config.setdefault("center", "native_mean")
        config.setdefault("residual_coordinate", "context_y_std_z")
        config.setdefault("head_support", "common_z_residual")
        (output_dir / "epi_config.json").write_text(
            json.dumps(config, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def load_sidecar(self, directory: str | Path) -> dict[str, Any]:
        if self.epi_head is None:
            raise RuntimeError(
                "Fit a context first so the v3 projection is initialized."
            )
        input_dir = Path(directory)
        state = torch.load(
            input_dir / "epi_head.pt",
            map_location=self.device,
            weights_only=True,
        )
        self.epi_head.load_state_dict(state)
        metadata = json.loads(
            (input_dir / "epi_config.json").read_text(encoding="utf-8")
        )
        if metadata.get("target_mode", "residual_mean") != "residual_mean":
            raise ValueError("TabCon requires a residual_mean checkpoint.")
        if metadata.get("residual_scale_mode", "std") != "std":
            raise ValueError("TabCon requires context standard deviation scaling.")
        if "residual_scale_min" in metadata:
            self.residual_scale_min = float(metadata["residual_scale_min"])
        if "residual_scale_max" in metadata:
            value = metadata["residual_scale_max"]
            self.residual_scale_max = None if value is None else float(value)
        if self._last_y_context_raw is not None:
            self._residual_raw_scale = self._compute_residual_raw_scale(
                self._last_y_context_raw
            )
        return metadata


def backbone_sha256(regressor: TabPFNRegressor) -> str:
    """Hash frozen model tensors to prove that training did not alter the backbone."""
    if not hasattr(regressor, "models_"):
        raise RuntimeError("The backbone is not initialized.")
    digest = hashlib.sha256()
    for model in regressor.models_:
        for name, tensor in sorted(model.state_dict().items()):
            digest.update(name.encode("utf-8"))
            raw_bytes = (
                tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            )
            digest.update(raw_bytes)
    return digest.hexdigest()
