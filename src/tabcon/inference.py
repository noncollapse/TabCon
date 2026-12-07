"""Final TabCon inference, independent of training and experiment runners."""

from __future__ import annotations
import json, math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
import torch
from tabcon.models.epihead import (
    EpiRegressorBatch,
    TabPFNEpiRegressor,
    iter_aligned_embeddings,
)
from tabcon.models.backbone import make_base


def read_json(path):
    return json.loads(Path(path).read_text())


def quantile_levels():
    return [0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975]


@dataclass(frozen=True)
class SystemSpec:
    name: str
    kind: str
    checkpoint: str | None = None
    target_mode: str | None = None
    source_checkpoint: str | None = None
    expert_checkpoint: str | None = None


class TabConPredictor:
    """Evaluate Source/Shrink/Expand residual experts with a task-level Router."""

    def __init__(self, spec: SystemSpec, *, device: str, n_estimators: int, seed: int):
        from tabcon.models.checkpoints import load_router
        from tabcon.models.specialists import load_head

        if spec.kind != "tabcon":
            raise ValueError("Only the final TabCon model is supported.")
        if not spec.checkpoint:
            raise ValueError(f"Missing sparse Router checkpoint for {spec.name}.")
        if not spec.source_checkpoint:
            raise ValueError(f"Missing source residual checkpoint for {spec.name}.")
        if not spec.expert_checkpoint:
            raise ValueError(f"Missing sparse specialist checkpoint for {spec.name}.")
        source_checkpoint = Path(spec.source_checkpoint)
        specialist_checkpoint = Path(spec.expert_checkpoint)
        metadata = read_json(source_checkpoint / "epi_config.json")
        self.source_head = (
            load_head(source_checkpoint, device).requires_grad_(False).eval()
        )
        self.shrink_head = (
            load_head(specialist_checkpoint / "shrink", device)
            .requires_grad_(False)
            .eval()
        )
        self.expand_head = (
            load_head(specialist_checkpoint / "expand", device)
            .requires_grad_(False)
            .eval()
        )
        self.router = load_router(Path(spec.checkpoint), device)
        self.router.requires_grad_(False).eval()
        self._router_expert_names = tuple(
            getattr(self.router, "expert_names", ("source", "shrink", "expand"))
        )
        if self._router_expert_names != ("source", "shrink", "expand"):
            raise RuntimeError("Router checkpoint declares unknown experts.")
        from tabcon.models.router import EMBEDDING_TASK_INPUT_SCHEMA

        self._embedding_only_router = (
            getattr(self.router, "input_schema", None) == EMBEDDING_TASK_INPUT_SCHEMA
        )
        self.model = TabPFNEpiRegressor(
            make_base(device=device, n_estimators=n_estimators, seed=seed),
            epi_head=self.source_head,
            target_mode="residual_mean",
            residual_scale_mode=str(metadata.get("residual_scale_mode", "std")),
            residual_scale_min=float(metadata.get("residual_scale_min", 1e-20)),
            residual_scale_max=None
            if metadata.get("residual_scale_max") is None
            else float(metadata["residual_scale_max"]),
        )
        self.spec = spec
        self.device = device
        self.n_estimators = int(n_estimators)
        self.seed = int(seed)
        self._cached_batch: EpiRegressorBatch | None = None
        self._cached_levels: tuple[float, ...] = ()
        self._cached_quantiles: dict[float, np.ndarray] = {}
        self._cached_nll: float | None = None
        self._cached_mean: np.ndarray | None = None
        self.last_router_weights: tuple[float, float, float] | None = None
        self.last_executed_experts: tuple[str, ...] | None = None

    def _fit_and_load(self, batch: EpiRegressorBatch) -> None:
        self.model.fit_context(batch)

    @staticmethod
    def _slice_rows(values: Any, start: int, end: int) -> Any:
        return values.iloc[start:end] if hasattr(values, "iloc") else values[start:end]

    @torch.inference_mode()
    def _compute_fitted(
        self,
        batch: EpiRegressorBatch,
        levels: tuple[float, ...],
        *,
        query_chunk_size: int,
    ) -> tuple[dict[float, np.ndarray], float | None, np.ndarray]:
        from tabcon.models.residual import FrozenEpisode
        from tabcon.models.specialists import ensemble_logits, head_estimator_logits
        from tabcon.models.distributions import native_probs_in_residual_coordinate

        criterion = self.model.base_regressor.znorm_space_bardist_
        raw_embedding_chunks: list[torch.Tensor] = []
        frozen_chunks: list[FrozenEpisode] = []
        native_mean_chunks: list[torch.Tensor] = []
        total_rows = len(batch.X_query_raw)
        chunk_size = max(1, int(query_chunk_size))
        for start in range(0, total_rows, chunk_size):
            end = min(start + chunk_size, total_rows)
            X_chunk = self._slice_rows(batch.X_query_raw, start, end)
            outputs = list(iter_aligned_embeddings(self.model.base_regressor, X_chunk))
            if not outputs:
                raise RuntimeError("TabPFN returned no aligned estimator outputs.")
            native_log_probs, native_mean_raw = native_probs_in_residual_coordinate(
                self.model, outputs
            )
            embeddings = tuple(
                (output.embedding.detach().float() for output in outputs)
            )
            frozen = FrozenEpisode(
                embeddings=embeddings,
                native_log_probs=native_log_probs,
                native_mean_raw=native_mean_raw.detach().float(),
                target_residual=torch.zeros_like(native_mean_raw, dtype=torch.float32),
                raw_scale=float(self.model.residual_raw_scale()),
                n_context=int(batch.X_context_raw.shape[0]),
                n_features=int(batch.X_context_raw.shape[1]),
            )
            native_mean_chunks.append(native_mean_raw.detach().float())
            raw_embedding_chunks.append(torch.stack(embeddings, dim=0))
            frozen_chunks.append(frozen)
        route = self.router(embeddings=torch.cat(raw_embedding_chunks, dim=1))
        active_indices = tuple(
            (
                int(index)
                for index in torch.nonzero(route["weights"] > 0, as_tuple=False)
                .flatten()
                .tolist()
            )
        )
        expected_active = min(
            int(getattr(self.router, "top_k", len(self._router_expert_names))),
            len(self._router_expert_names),
        )
        if len(active_indices) != expected_active:
            raise RuntimeError(
                "Embedding-only Router produced an invalid active expert count."
            )
        names = self._router_expert_names
        head_by_name = {
            "source": self.source_head,
            "shrink": self.shrink_head,
            "expand": self.expand_head,
        }
        selected_logits: dict[int, torch.Tensor] = {}
        for index in active_indices:
            selected_logits[index] = torch.cat(
                [
                    ensemble_logits(
                        head_estimator_logits(head_by_name[names[index]], frozen_chunk)
                    )
                    .detach()
                    .float()
                    for frozen_chunk in frozen_chunks
                ],
                dim=0,
            )
        mixed_probability = sum(
            (
                route["weights"][index] * selected_logits[index].softmax(dim=-1)
                for index in active_indices
            )
        )
        mixed_logits = mixed_probability.clamp_min(1e-12).log()
        self.last_executed_experts = tuple((names[index] for index in active_indices))
        native_mean = torch.cat(native_mean_chunks, dim=0)
        raw_scale = float(self.model.residual_raw_scale())
        quantiles = {
            level: (native_mean + raw_scale * criterion.icdf(mixed_logits, level))
            .detach()
            .cpu()
            .numpy()
            for level in levels
        }
        mean = (
            (native_mean + raw_scale * criterion.mean(mixed_logits))
            .detach()
            .cpu()
            .numpy()
        )
        nll = None
        if levels:
            target_raw = torch.as_tensor(
                np.asarray(batch.f_query_oracle_raw),
                device=native_mean.device,
                dtype=native_mean.dtype,
            )
            target_z = (target_raw - native_mean) / raw_scale
            nll = float(
                (criterion(mixed_logits, target_z).mean() + math.log(raw_scale)).item()
            )
        weights = route["weights"].detach().cpu().tolist()
        weight_by_name = dict(zip(self._router_expert_names, weights, strict=True))
        self.last_router_weights = (
            float(weight_by_name.get("source", 0.0)),
            float(weight_by_name.get("shrink", 0.0)),
            float(weight_by_name.get("expand", 0.0)),
        )
        return (quantiles, nll, mean)

    def _compute(
        self,
        batch: EpiRegressorBatch,
        levels: tuple[float, ...],
        *,
        query_chunk_size: int,
    ) -> None:
        if self._cached_batch is batch and self._cached_levels == levels:
            return
        self._fit_and_load(batch)
        quantiles, nll, mean = self._compute_fitted(
            batch, levels, query_chunk_size=query_chunk_size
        )
        self._cached_batch = batch
        self._cached_levels = levels
        self._cached_quantiles = quantiles
        self._cached_nll = nll
        self._cached_mean = mean



    def quantiles(
        self, batch: EpiRegressorBatch, levels: list[float]
    ) -> dict[float, np.ndarray]:
        level_tuple = tuple((float(level) for level in levels))
        self._compute(
            batch, level_tuple, query_chunk_size=len(batch.f_query_oracle_raw)
        )
        return self._cached_quantiles

    def evaluate_chunked(
        self, batch: EpiRegressorBatch, levels: list[float], *, query_chunk_size: int
    ) -> dict[float, np.ndarray]:
        level_tuple = tuple((float(level) for level in levels))
        self._compute(batch, level_tuple, query_chunk_size=query_chunk_size)
        return self._cached_quantiles

    def nll(self, batch: EpiRegressorBatch, target: np.ndarray) -> float:
        del target
        if self._cached_batch is not batch or self._cached_nll is None:
            self._compute(
                batch,
                tuple(quantile_levels()),
                query_chunk_size=len(batch.f_query_oracle_raw),
            )
        if self._cached_nll is None:
            raise RuntimeError("Sparse Difficulty-MoE NLL was not computed.")
        return self._cached_nll
