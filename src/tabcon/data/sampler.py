"""Deterministic easy/medium/hard synthetic episode mixture."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tabcon.models.epihead import EpiRegressorBatch

from tabcon.data.scm_generator import SCMGenerator
from tabcon.data.realx_geometry_prior import RealXGeometryPrior


Difficulty = Literal["easy", "medium", "hard"]
DIFFICULTIES: tuple[Difficulty, ...] = ("easy", "medium", "hard")


def _stable_seed(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


@dataclass(frozen=True)
class BalancedEpisode:
    batch: EpiRegressorBatch
    seed: int
    difficulty: Difficulty
    source_family: str
    profile: str
    source_metadata: dict[str, Any]

    def metadata(self) -> dict[str, Any]:
        return {
            "seed": int(self.seed),
            "generator_version": "difficulty_balanced",
            "difficulty": self.difficulty,
            "source_family": self.source_family,
            "profile": self.profile,
            "source": self.source_metadata,
        }


SCM_PROFILES: dict[Difficulty, tuple[dict[str, Any], ...]] = {
    "easy": (
        dict(target="regular", noise="near_zero", n=2048, d=10, mode="clean"),
        dict(target="bounded", noise="near_zero", n=1024, d=20, mode="clean"),
        dict(target="near_constant", noise="gaussian", n=1024, d=10, mode="clean"),
        dict(target="regular", noise="gaussian", n=1024, d=20, mode="clean"),
    ),
    "medium": (
        dict(target="regular", noise="gaussian", n=512, d=40, mode="clean"),
        dict(target="bounded", noise="student_t", n=512, d=40, mode="clean"),
        dict(target="quantized", noise="gaussian", n=256, d=40, mode="clean"),
        dict(target="regular", noise="heteroscedastic", n=512, d=60, mode="clean"),
    ),
    "hard": (
        dict(target="discontinuous", noise="gaussian", n=128, d=80, mode="clean"),
        dict(target="heavy_tailed", noise="student_t", n=128, d=80, mode="clean"),
        dict(target="regular", noise="high_noise", n=128, d=120, mode="clean"),
        dict(
            target="regular",
            noise="asymmetric_contamination",
            n=256,
            d=80,
            mode="clean",
        ),
        dict(
            target="regular",
            noise="heteroscedastic",
            n=128,
            d=120,
            mode="categorical_missing",
        ),
    ),
}


REALX_PROFILES: dict[Difficulty, tuple[dict[str, Any], ...]] = {
    "easy": (
        dict(
            geometry="independent_gaussian",
            feature="continuous",
            mapping="linear",
            noise="near_zero",
            fan="low",
            n=2048,
            d=10,
            strength=0.01,
            informative=0.30,
            complexity=0.10,
        ),
        dict(
            geometry="correlated_gaussian",
            feature="continuous",
            mapping="gam",
            noise="near_zero",
            fan="medium",
            n=1024,
            d=20,
            strength=0.01,
            informative=0.50,
            complexity=0.20,
        ),
        dict(
            geometry="low_rank",
            feature="continuous",
            mapping="monotone",
            noise="gaussian",
            fan="medium",
            n=1024,
            d=20,
            strength=0.03,
            informative=0.50,
            complexity=0.20,
        ),
        dict(
            geometry="independent_gaussian",
            feature="mixed",
            mapping="sparse_linear",
            noise="gaussian",
            fan="low",
            n=1024,
            d=40,
            strength=0.03,
            informative=0.20,
            complexity=0.20,
        ),
        dict(
            geometry="block_correlated",
            feature="continuous",
            mapping="gp",
            noise="near_zero",
            fan="low",
            n=1024,
            d=20,
            strength=0.01,
            informative=0.35,
            complexity=0.20,
        ),
    ),
    "medium": (
        dict(
            geometry="correlated_gaussian",
            feature="continuous",
            mapping="piecewise_smooth",
            noise="gaussian",
            fan="medium",
            n=512,
            d=40,
            strength=0.10,
            informative=0.60,
            complexity=0.50,
        ),
        dict(
            geometry="block_correlated",
            feature="mixed",
            mapping="polynomial_interaction",
            noise="heteroscedastic",
            fan="medium",
            n=512,
            d=40,
            strength=0.10,
            informative=0.50,
            complexity=0.50,
        ),
        dict(
            geometry="low_rank",
            feature="onehot",
            mapping="forest",
            noise="gaussian",
            fan="local_global",
            n=512,
            d=60,
            strength=0.10,
            informative=0.70,
            complexity=0.55,
        ),
        dict(
            geometry="multimodal",
            feature="continuous",
            mapping="rff",
            noise="gaussian",
            fan="medium",
            n=512,
            d=60,
            strength=0.10,
            informative=0.60,
            complexity=0.50,
        ),
        dict(
            geometry="clustered",
            feature="mixed",
            mapping="random_nn",
            noise="student_t",
            fan="medium",
            n=256,
            d=80,
            strength=0.10,
            informative=0.60,
            complexity=0.55,
        ),
    ),
    "hard": (
        dict(
            geometry="anisotropic",
            feature="continuous",
            mapping="rff",
            noise="near_zero",
            fan="all",
            n=128,
            d=120,
            strength=0.01,
            informative=1.00,
            complexity=0.90,
        ),
        dict(
            geometry="heavy_tailed",
            feature="mixed",
            mapping="forest",
            noise="student_t",
            fan="all",
            n=128,
            d=80,
            strength=0.30,
            informative=1.00,
            complexity=0.90,
        ),
        dict(
            geometry="near_collinear",
            feature="onehot",
            mapping="threshold",
            noise="heteroscedastic",
            fan="all",
            n=128,
            d=120,
            strength=0.30,
            informative=1.00,
            complexity=0.90,
        ),
        dict(
            geometry="sparse_latent",
            feature="sparse_binary",
            mapping="polynomial_interaction",
            noise="label_contamination",
            fan="local_global",
            n=128,
            d=120,
            strength=0.30,
            informative=0.25,
            complexity=0.90,
        ),
        dict(
            geometry="mixed_local_global",
            feature="mixed",
            mapping="mixed_sparse_dense",
            noise="regime_dependent",
            fan="local_global",
            n=256,
            d=120,
            strength=0.30,
            informative=0.80,
            complexity=0.90,
        ),
        dict(
            geometry="clustered",
            feature="categorical",
            mapping="localized_bumps",
            noise="mixture",
            fan="all",
            n=128,
            d=80,
            strength=0.30,
            informative=1.00,
            complexity=0.85,
        ),
    ),
}


class DifficultyBalancedGenerator:
    """Exact one-third difficulty mixture with 60/40 G2/geometry replay."""

    def __init__(
        self,
        *,
        base_seed: int,
        prior_config: str | Path,
        query_size: int = 128,
        query_pool_size: int | None = None,
    ) -> None:
        self.base_seed = int(base_seed)
        self.prior_config = Path(prior_config)
        self.query_size = int(query_size)
        self.query_pool_size = None if query_pool_size is None else int(query_pool_size)

    @staticmethod
    def schedule(step: int) -> tuple[Difficulty, str, int]:
        if step < 1:
            raise ValueError("step must be positive")
        zero = step - 1
        difficulty = DIFFICULTIES[zero % len(DIFFICULTIES)]
        source_slot = (zero // len(DIFFICULTIES)) % 5
        source = "scm" if source_slot < 3 else "realx_geometry"
        profile_index = zero // (len(DIFFICULTIES) * 5)
        return difficulty, source, profile_index


    def sample(self, step: int) -> BalancedEpisode:
        difficulty, source, profile_index = self.schedule(step)
        # This historical hash token preserves the original training task sequence.
        seed_source = "generator_v2" if source == "scm" else source
        seed = _stable_seed(self.base_seed, difficulty, seed_source, profile_index)
        if source == "scm":
            profiles = SCM_PROFILES[difficulty]
            spec = profiles[profile_index % len(profiles)]
            generator = SCMGenerator(
                base_seed=seed,
                real_x_probability=0.0,
                context_min=int(spec["n"]),
                context_max=int(spec["n"]),
                query_choices=(self.query_size,),
                query_pool_size=self.query_pool_size,
                feature_min=int(spec["d"]),
                feature_max=int(spec["d"]),
                forced_target_regime=spec["target"],
                forced_noise_regime=spec["noise"],
                forced_source="synthetic",
                feature_mode=str(spec["mode"]),
            )
            generated = generator.sample(profile_index + 1)
            profile = (
                f"scm:{spec['target']}:{spec['noise']}:"
                f"n{spec['n']}:d{spec['d']}:{spec['mode']}"
            )
        else:
            profiles = REALX_PROFILES[difficulty]
            spec = profiles[profile_index % len(profiles)]
            generator = RealXGeometryPrior(
                base_seed=seed,
                split="train",
                config_path=self.prior_config,
                forced_geometry=str(spec["geometry"]),
                forced_feature_type=str(spec["feature"]),
                forced_mapping=str(spec["mapping"]),
                forced_noise=str(spec["noise"]),
                forced_fan_in_mode=str(spec["fan"]),
                forced_n_context=int(spec["n"]),
                forced_n_query=self.query_size,
                query_pool_size=self.query_pool_size,
                forced_n_features=int(spec["d"]),
                forced_noise_strength=float(spec["strength"]),
                forced_informative_fraction=float(spec["informative"]),
                forced_complexity=float(spec["complexity"]),
                forced_target_transform="regular",
                clean_corruptions=difficulty == "easy",
            )
            generated = generator.sample(profile_index + 1)
            profile = (
                f"realx:{spec['geometry']}:{spec['feature']}:{spec['mapping']}:"
                f"{spec['noise']}:n{spec['n']}:d{spec['d']}"
            )
        metadata = generated.metadata()
        return BalancedEpisode(
            batch=generated.batch,
            seed=int(generated.seed),
            difficulty=difficulty,
            source_family=source,
            profile=profile,
            source_metadata=metadata,
        )
