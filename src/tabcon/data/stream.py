"""Deterministic synthetic task stream for specialist and router training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tabcon.models.epihead import EpiRegressorBatch

from tabcon.data.mixture_generator import MixtureGenerator
from tabcon.data.sampler import (
    DifficultyBalancedGenerator,
)


Split = Literal["train", "validation", "test"]


@dataclass(frozen=True)
class StreamEpisode:
    batch: EpiRegressorBatch
    seed: int
    source_family: str
    proposal_stratum: str
    metadata_payload: dict[str, Any]

    def metadata(self) -> dict[str, Any]:
        return {
            "seed": int(self.seed),
            "source_family": self.source_family,
            "proposal_stratum": self.proposal_stratum,
            "proposal_stratum_is_training_label": False,
            "source": self.metadata_payload,
        }


class GeneralDifficultyStream:
    """60% general SCM/geometry plus 40% broad profile proposals.

    The easy/medium/hard names in the profile proposal are retained only for
    stratified auditing. They never determine expert responsibility.
    """

    _SPLIT_OFFSETS = {
        "train": 0,
        "validation": 100_000_019,
        "test": 200_000_033,
    }

    def __init__(
        self,
        *,
        base_seed: int,
        prior_config: str | Path,
        split: Split,
        query_size: int = 128,
        query_pool_size: int | None = None,
        geometry_probability: float = 0.40,
    ) -> None:
        if split not in self._SPLIT_OFFSETS:
            raise ValueError(f"Unknown split {split!r}.")
        seed = int(base_seed) + self._SPLIT_OFFSETS[split]
        self.split = split
        self.general = MixtureGenerator(
            base_seed=seed + 11_003,
            geometry_probability=geometry_probability,
            geometry_config=prior_config,
            split=split,
            query_choices=(int(query_size),),
            query_pool_size=query_pool_size,
        )
        self.profiles = DifficultyBalancedGenerator(
            base_seed=seed + 29_011,
            prior_config=prior_config,
            query_size=int(query_size),
            query_pool_size=query_pool_size,
        )

    @staticmethod
    def source_for_step(step: int) -> str:
        if step < 1:
            raise ValueError("step must be positive.")
        return "mixture_generator" if (step - 1) % 5 < 3 else "profile_proposal"

    def sample(self, step: int) -> StreamEpisode:
        source = self.source_for_step(step)
        local_index = (step - 1) // 5 * 3 + ((step - 1) % 5)
        if source == "mixture_generator":
            generated = self.general.sample(local_index + 1)
            return StreamEpisode(
                batch=generated.batch,
                seed=int(generated.seed),
                source_family=f"mixture_generator:{generated.source_family}",
                proposal_stratum="unlabelled_general",
                metadata_payload=generated.metadata(),
            )
        profile_index = (step - 1) // 5 * 2 + ((step - 1) % 5 - 3)
        generated = self.profiles.sample(profile_index + 1)
        return StreamEpisode(
            batch=generated.batch,
            seed=int(generated.seed),
            source_family=f"profile:{generated.source_family}",
            proposal_stratum=str(generated.difficulty),
            metadata_payload=generated.metadata(),
        )
