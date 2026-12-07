"""Embedding-attention task router over Global, Shrink, and Expand."""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
from torch import nn

from tabcon.models.residual import FrozenEpisode


SIZE_FEATURE_NAMES = (
    "log1p_n_context",
    "log1p_n_features",
    "log_feature_context_ratio",
)

# Serialized identifiers are retained for existing trained checkpoints.
EMBEDDING_TASK_INPUT_SCHEMA = "embedding_attention_task_v1"
INPUT_SCHEMAS = (EMBEDDING_TASK_INPUT_SCHEMA,)
TASK_EMBEDDING_TOP2_DIRECT_METHOD = "task_embedding_top2_direct_router_v1"
TASK_EMBEDDING_TOP2_CVAR_METHOD = "task_embedding_top2_hierarchical_cvar_router_v1"
THREE_EXPERT_NAMES = ("source", "shrink", "expand")
EXPERT_SETS = {
    "source_shrink_expand": THREE_EXPERT_NAMES,
}


class DirectProperScoreTaskRouter(nn.Module):
    """Task-level soft Router trained only through the final mixture score."""

    def __init__(
        self,
        *,
        embedding_dim: int,
        shape_dim: int,
        size_mean: list[float] | tuple[float, ...],
        size_std: list[float] | tuple[float, ...],
        embedding_hidden: int = 96,
        token_hidden: int = 96,
        size_dropout_probability: float = 0.0,
        top_k: int = 2,
        routing_temperature: float = 1.0,
        straight_through_topk: bool = True,
        pooling_mode: str = "attention",
        attention_pool_heads: int = 4,
        input_schema: str = EMBEDDING_TASK_INPUT_SCHEMA,
        expert_names: list[str] | tuple[str, ...] = THREE_EXPERT_NAMES,
    ) -> None:
        super().__init__()
        if len(size_mean) != len(SIZE_FEATURE_NAMES) or len(size_std) != len(
            SIZE_FEATURE_NAMES
        ):
            raise ValueError("Size normalization must contain three features.")
        if any(float(value) <= 0 for value in size_std):
            raise ValueError("Size standard deviations must be positive.")
        if not 0.0 <= float(size_dropout_probability) < 1.0:
            raise ValueError("size_dropout_probability must be in [0, 1).")
        expert_names = tuple(str(name) for name in expert_names)
        if expert_names != THREE_EXPERT_NAMES:
            raise ValueError("Expected the three experts: source, shrink, expand.")
        if int(top_k) != 2:
            raise ValueError("TabCon uses exactly two active experts.")
        if not straight_through_topk:
            raise ValueError("TabCon training uses straight-through Top-2 routing.")
        if float(routing_temperature) <= 0.0:
            raise ValueError("routing_temperature must be positive.")
        if pooling_mode != "attention":
            raise ValueError("Embedding-only routing requires attention pooling.")
        if int(attention_pool_heads) < 1:
            raise ValueError("attention_pool_heads must be positive.")
        if input_schema not in INPUT_SCHEMAS:
            raise ValueError(f"Unknown Router input schema: {input_schema}")
        if input_schema == EMBEDDING_TASK_INPUT_SCHEMA and pooling_mode != "attention":
            raise ValueError("Embedding-only task routing requires attention pooling.")
        self.embedding_dim = int(embedding_dim)
        self.shape_dim = int(shape_dim)
        self.embedding_hidden = int(embedding_hidden)
        self.token_hidden = int(token_hidden)
        self.size_dropout_probability = float(size_dropout_probability)
        self.top_k = int(top_k)
        self.routing_temperature = float(routing_temperature)
        self.straight_through_topk = bool(straight_through_topk)
        self.pooling_mode = str(pooling_mode)
        self.attention_pool_heads = int(attention_pool_heads)
        self.input_schema = str(input_schema)
        self.expert_names = expert_names
        self.num_experts = len(expert_names)
        # Archived final checkpoints contain these buffers; routing never reads them.
        self.register_buffer(
            "size_mean", torch.as_tensor(size_mean, dtype=torch.float32)
        )
        self.register_buffer("size_std", torch.as_tensor(size_std, dtype=torch.float32))
        if self.shape_dim != 0:
            raise ValueError("Embedding-only task routing requires shape_dim=0.")
        if self.size_dropout_probability != 0.0:
            raise ValueError(
                "Embedding-only task routing cannot use explicit size dropout."
            )
        self.query_token_encoder = nn.Sequential(
            nn.LayerNorm(self.embedding_dim, elementwise_affine=False),
            nn.Linear(self.embedding_dim, self.embedding_hidden),
            nn.GELU(),
            nn.Linear(self.embedding_hidden, self.token_hidden),
            nn.GELU(),
        )
        self.query_attention_queries = nn.Parameter(
            torch.empty(self.attention_pool_heads, self.token_hidden)
        )
        nn.init.normal_(
            self.query_attention_queries,
            mean=0.0,
            std=self.token_hidden**-0.5,
        )
        self.estimator_projection = nn.Sequential(
            nn.Linear(
                (self.attention_pool_heads + 2) * self.token_hidden,
                self.token_hidden,
            ),
            nn.GELU(),
            nn.Linear(self.token_hidden, self.token_hidden),
            nn.GELU(),
        )
        self.task_router = nn.Sequential(
            nn.Linear(2 * self.token_hidden, self.token_hidden),
            nn.GELU(),
            nn.Linear(self.token_hidden, self.num_experts),
        )
        nn.init.zeros_(self.task_router[-1].weight)
        nn.init.zeros_(self.task_router[-1].bias)

    def forward(
        self,
        *,
        embeddings: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return self._forward_embedding_task(embeddings=embeddings)

    def _forward_embedding_task(
        self,
        *,
        embeddings: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        if embeddings is None:
            raise ValueError("Embedding-only task routing requires raw embeddings.")
        if embeddings.ndim != 3 or embeddings.shape[-1] != self.embedding_dim:
            raise ValueError(
                "Expected embeddings with shape [estimators, queries, embedding_dim]."
            )
        if embeddings.shape[0] < 1 or embeddings.shape[1] < 1:
            raise ValueError(
                "Embedding-only task routing needs non-empty estimators/queries."
            )
        token = self.query_token_encoder(embeddings)
        attention_scores = torch.einsum(
            "eqh,ah->eqa", token, self.query_attention_queries
        ) / math.sqrt(self.token_hidden)
        attention_weights = attention_scores.softmax(dim=1)
        attended = torch.einsum("eqa,eqh->eah", attention_weights, token)
        query_mean = token.mean(dim=1)
        query_std = token.std(dim=1, unbiased=False)
        estimator_summary = self.estimator_projection(
            torch.cat([query_mean, query_std, attended.flatten(start_dim=1)], dim=-1)
        )
        task_embedding = torch.cat(
            [
                estimator_summary.mean(dim=0),
                estimator_summary.std(dim=0, unbiased=False),
            ],
            dim=-1,
        )
        logits = self.task_router(task_embedding)
        return self._route_outputs(
            logits=logits,
            token=token,
            normalized_size=embeddings.new_empty((0,)),
            attention_weights=attention_weights,
            task_embedding=task_embedding,
        )

    def _route_outputs(
        self,
        *,
        logits: torch.Tensor,
        token: torch.Tensor,
        normalized_size: torch.Tensor,
        attention_weights: torch.Tensor | None,
        task_embedding: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        dense_weights = (logits / self.routing_temperature).softmax(dim=-1)
        dense_floor = torch.finfo(dense_weights.dtype).tiny
        dense_weights = dense_weights.clamp_min(dense_floor)
        dense_weights = dense_weights / dense_weights.sum().clamp_min(1e-12)
        selected = torch.topk(dense_weights, k=self.top_k, dim=-1).indices
        mask = torch.zeros_like(dense_weights).scatter(-1, selected, 1.0)
        sparse_weights = dense_weights * mask
        # Extreme logits can make a selected float32 softmax entry underflow
        # to zero. Preserve its support with negligible numerical mass.
        active_floor = torch.finfo(dense_weights.dtype).tiny
        sparse_weights = torch.where(
            mask.bool(), sparse_weights.clamp_min(active_floor), sparse_weights
        )
        sparse_weights = sparse_weights / sparse_weights.sum().clamp_min(1e-12)
        if self.training and self.straight_through_topk:
            weights = dense_weights + (sparse_weights - dense_weights).detach()
        else:
            weights = sparse_weights
        entropy = -(weights * weights.clamp_min(1e-12).log()).sum() / math.log(
            float(self.num_experts)
        )
        return {
            "weights": weights,
            "dense_weights": dense_weights,
            "logits": logits,
            "selected_experts": selected,
            "active_expert_count": int(min(self.top_k, dense_weights.numel())),
            "token": token,
            "task_embedding": task_embedding,
            "normalized_size": normalized_size,
            "weight_entropy": entropy,
            "pool_attention_weights": attention_weights,
        }


def direct_router_inputs(frozen: FrozenEpisode) -> dict[str, torch.Tensor]:
    embeddings = torch.stack([item.float() for item in frozen.embeddings], dim=0)
    return {"embeddings": embeddings}


def router_forward_inputs(
    router: DirectProperScoreTaskRouter,
    inputs: Mapping[str, torch.Tensor | int],
) -> dict[str, torch.Tensor | int]:
    """Return only the fields allowed by the checkpoint's declared input schema."""
    if router.input_schema == EMBEDDING_TASK_INPUT_SCHEMA:
        embeddings = inputs.get("embeddings")
        if not isinstance(embeddings, torch.Tensor):
            raise ValueError("Embedding-only Router inputs are missing raw embeddings.")
        return {"embeddings": embeddings}
    raise ValueError("Only embedding-attention task routing is supported.")


def mixture_logits(
    logits_by_expert: tuple[torch.Tensor, ...] | list[torch.Tensor],
    weights: torch.Tensor | tuple[float, ...] | list[float],
) -> torch.Tensor:
    """Mix any declared expert set in probability space on a shared support."""
    if len(logits_by_expert) != 3:
        raise ValueError("Expected Source, Shrink, and Expand distributions.")
    shape = logits_by_expert[0].shape
    if any(item.shape != shape for item in logits_by_expert):
        raise ValueError("All expert distributions must have identical shape.")
    probability = torch.stack(
        [item.float().softmax(dim=-1) for item in logits_by_expert], dim=0
    )
    mixture_weights = torch.as_tensor(
        weights, device=probability.device, dtype=probability.dtype
    )
    if mixture_weights.shape != (len(logits_by_expert),):
        raise ValueError("Mixture weights must align with the declared experts.")
    if not torch.isfinite(mixture_weights).all() or (mixture_weights < 0).any():
        raise ValueError("Mixture weights must be finite and nonnegative.")
    mixture_weights = mixture_weights / mixture_weights.sum().clamp_min(1e-12)
    mixed = (probability * mixture_weights[:, None, None]).sum(dim=0)
    return mixed.clamp_min(1e-12).log()


def model_config(router: DirectProperScoreTaskRouter) -> Mapping[str, Any]:
    return {
        "embedding_dim": router.embedding_dim,
        "shape_dim": router.shape_dim,
        "size_mean": router.size_mean.detach().cpu().tolist(),
        "size_std": router.size_std.detach().cpu().tolist(),
        "embedding_hidden": router.embedding_hidden,
        "token_hidden": router.token_hidden,
        "size_dropout_probability": router.size_dropout_probability,
        "top_k": router.top_k,
        "routing_temperature": router.routing_temperature,
        "straight_through_topk": router.straight_through_topk,
        "pooling_mode": router.pooling_mode,
        "attention_pool_heads": router.attention_pool_heads,
        "input_schema": router.input_schema,
        "expert_names": list(router.expert_names),
    }


__all__ = [
    "DirectProperScoreTaskRouter",
    "EMBEDDING_TASK_INPUT_SCHEMA",
    "EXPERT_SETS",
    "INPUT_SCHEMAS",
    "SIZE_FEATURE_NAMES",
    "TASK_EMBEDDING_TOP2_CVAR_METHOD",
    "TASK_EMBEDDING_TOP2_DIRECT_METHOD",
    "THREE_EXPERT_NAMES",
    "direct_router_inputs",
    "mixture_logits",
    "model_config",
    "router_forward_inputs",
]
