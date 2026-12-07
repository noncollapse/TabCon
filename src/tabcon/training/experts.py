"""Frozen Global/Shrink/Expand outputs used during router training."""

from __future__ import annotations
from typing import Any
import torch
from tabcon.models.residual import ensemble_logits, head_estimator_logits


def task_distributions(
    *,
    frozen: Any,
    source_head: torch.nn.Module,
    shrink_head: torch.nn.Module,
    expand_head: torch.nn.Module,
) -> dict[str, torch.Tensor]:
    return {
        "source": ensemble_logits(head_estimator_logits(source_head, frozen)),
        "shrink": ensemble_logits(head_estimator_logits(shrink_head, frozen)),
        "expand": ensemble_logits(head_estimator_logits(expand_head, frozen)),
    }
