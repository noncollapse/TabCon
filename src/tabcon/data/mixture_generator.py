"""SCM/geometry mixture used in specialist and router training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tabcon.models.epihead import EpiRegressorBatch

from tabcon.data.scm_generator import SCMGenerator
from tabcon.data.realx_geometry_prior import RealXGeometryPrior, Split


@dataclass(frozen=True)
class MixtureEpisode:
    batch: EpiRegressorBatch
    seed: int
    source_family: str
    source_metadata: dict[str, Any]
    geometry_probability: float

    @property
    def config(self) -> dict[str, Any]:
        return self.metadata()

    def metadata(self) -> dict[str, Any]:
        return {
            "seed": int(self.seed),
            "generator_version": "scm_geometry_mixture",
            "source_family": self.source_family,
            "geometry_probability": float(self.geometry_probability),
            "source": self.source_metadata,
        }


class MixtureGenerator:
    """Deterministic mixture that leaves SCM generator unchanged."""

    def __init__(
        self,
        *,
        base_seed: int,
        geometry_probability: float = 0.25,
        geometry_config: str | Path | None = None,
        split: Split = "train",
        query_choices: tuple[int, ...] | None = None,
        query_pool_size: int | None = None,
    ) -> None:
        if not 0.0 <= geometry_probability <= 1.0:
            raise ValueError("geometry_probability must be in [0, 1].")
        self.base_seed = int(base_seed)
        self.geometry_probability = float(geometry_probability)
        scm_queries = (32, 64, 128, 256) if query_choices is None else query_choices
        self.scm = SCMGenerator(
            base_seed=self.base_seed + 13_000_019,
            real_x_probability=0.0,
            query_choices=scm_queries,
            query_pool_size=query_pool_size,
        )
        self.geometry = RealXGeometryPrior(
            base_seed=self.base_seed + 29_000_021,
            split=split,
            config_path=geometry_config,
            query_choices=query_choices,
            query_pool_size=query_pool_size,
        )

    def source_family_for_step(self, step: int) -> str:
        """Return the deterministic mixture choice without generating an episode."""
        choice_rng = np.random.default_rng(
            np.random.SeedSequence([self.base_seed, int(step), 97_003])
        )
        return (
            "realx_geometry"
            if choice_rng.random() < self.geometry_probability
            else "scm"
        )

    def sample(self, step: int) -> MixtureEpisode:
        use_geometry = self.source_family_for_step(step) == "realx_geometry"
        generated = self.geometry.sample(step) if use_geometry else self.scm.sample(step)
        metadata = (
            generated.metadata()
            if hasattr(generated, "metadata")
            else {"seed": generated.seed, "config": generated.config}
        )
        return MixtureEpisode(
            batch=generated.batch,
            seed=int(generated.seed),
            source_family="realx_geometry" if use_geometry else "scm",
            source_metadata=metadata,
            geometry_probability=self.geometry_probability,
        )
