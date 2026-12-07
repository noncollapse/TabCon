"""Load independent residual-head checkpoints."""

from pathlib import Path
from typing import Mapping
import torch
from torch import nn
from tabcon.models.epihead import EpiHead


def load_head_state(
    checkpoint: Path, *, device: torch.device | str
) -> dict[str, torch.Tensor]:
    path = checkpoint / "epi_head.pt" if checkpoint.is_dir() else checkpoint
    state = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Invalid EpiHead state at {path}.")
    return {str(key): value.detach().to(device) for key, value in state.items()}


def build_head_from_state(state: Mapping[str, torch.Tensor]) -> EpiHead:
    required = (
        "projection.0.weight",
        "projection.0.bias",
        "projection.2.weight",
        "projection.2.bias",
    )
    if tuple((key for key in required if key not in state)):
        missing = [key for key in required if key not in state]
        raise ValueError(f"Unsupported EpiHead state; missing {missing}.")
    first_weight = state["projection.0.weight"]
    output_weight = state["projection.2.weight"]
    hidden, input_dim = map(int, first_weight.shape)
    bars, output_hidden = map(int, output_weight.shape)
    if hidden != output_hidden:
        raise ValueError("EpiHead hidden dimensions do not align.")
    projection = nn.Sequential(
        nn.Linear(input_dim, hidden), nn.GELU(), nn.Linear(hidden, bars)
    )
    head = EpiHead(projection)
    head.load_state_dict(dict(state), strict=True)
    return head


def load_router(path: Path, device: str):
    from tabcon.models.router import DirectProperScoreTaskRouter

    payload = torch.load(
        Path(path) / "router.pt", map_location=device, weights_only=True
    )
    router = DirectProperScoreTaskRouter(**payload["model_config"]).to(device)
    router.load_state_dict(payload["state_dict"], strict=True)
    return router
