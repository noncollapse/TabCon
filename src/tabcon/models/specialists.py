"""Core utilities for the sparse calibration-specialist residual MoE.

The frozen Global residual head remains the default expert.  A shrink specialist
owns tasks on which that source distribution over-covers, while an expand
specialist owns tasks on which it under-covers.  Mapping-family names are never
used for assignment or routing.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import torch
from tabpfn.architectures.base.bar_distribution import BarDistribution
from tabcon.models.residual import (
    COVERAGES,
    distribution_metrics_z as distribution_metrics_z,
    ensemble_logits as ensemble_logits,
    head_estimator_logits as head_estimator_logits,
    load_head as load_head,
    materialize_episode as materialize_episode,
    midpoint_crps as midpoint_crps,
    parameter_count as parameter_count,
    state_dict_cpu as state_dict_cpu,
)

CALIBRATION_WEIGHTS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)
EXPERT_NAMES: tuple[str, ...] = ("source", "shrink", "expand")


@dataclass(frozen=True)
class CalibrationProfile:
    """Task-level calibration evidence from the frozen source distribution."""

    signed_error: float
    weighted_abs_error: float
    lower_miss_error: float
    upper_miss_error: float
    tail_imbalance: float
    coverages: tuple[float, ...]
    lengths: tuple[float, ...]

    def as_dict(self) -> dict[str, float]:
        payload = {
            "source_calibration_signed_error": self.signed_error,
            "source_calibration_weighted_abs_error": self.weighted_abs_error,
            "source_lower_miss_error": self.lower_miss_error,
            "source_upper_miss_error": self.upper_miss_error,
            "source_tail_imbalance": self.tail_imbalance,
        }
        for coverage, observed, length in zip(
            COVERAGES, self.coverages, self.lengths, strict=True
        ):
            suffix = int(round(100 * coverage))
            payload[f"source_coverage_{suffix}"] = observed
            payload[f"source_length_{suffix}_z"] = length
        return payload


@torch.no_grad()
def source_calibration_profile(
    logits: torch.Tensor, target: torch.Tensor, criterion: BarDistribution
) -> CalibrationProfile:
    """Measure whether the source intervals are too narrow or too wide.

    Positive signed error means over-coverage and therefore a shrink task;
    negative signed error means under-coverage and therefore an expand task.
    Both tails are recorded separately so a location shift cannot masquerade as
    a width correction.
    """
    weights = torch.tensor(
        CALIBRATION_WEIGHTS, device=target.device, dtype=torch.float32
    )
    weights = weights / weights.sum()
    observed: list[torch.Tensor] = []
    lengths: list[torch.Tensor] = []
    lower_errors: list[torch.Tensor] = []
    upper_errors: list[torch.Tensor] = []
    for coverage in COVERAGES:
        alpha = 1.0 - float(coverage)
        lower = criterion.icdf(logits, alpha / 2.0)
        upper = criterion.icdf(logits, 1.0 - alpha / 2.0)
        inside = ((target >= lower) & (target <= upper)).float().mean()
        lower_miss = (target < lower).float().mean()
        upper_miss = (target > upper).float().mean()
        observed.append(inside)
        lengths.append((upper - lower).mean())
        lower_errors.append(lower_miss - alpha / 2.0)
        upper_errors.append(upper_miss - alpha / 2.0)
    coverage_tensor = torch.stack(observed)
    nominal = torch.tensor(COVERAGES, device=target.device, dtype=torch.float32)
    signed = ((coverage_tensor - nominal) * weights).sum()
    weighted_abs = ((coverage_tensor - nominal).abs() * weights).sum()
    lower_error = (torch.stack(lower_errors) * weights).sum()
    upper_error = (torch.stack(upper_errors) * weights).sum()
    return CalibrationProfile(
        signed_error=float(signed.item()),
        weighted_abs_error=float(weighted_abs.item()),
        lower_miss_error=float(lower_error.item()),
        upper_miss_error=float(upper_error.item()),
        tail_imbalance=float((lower_error - upper_error).item()),
        coverages=tuple((float(value.item()) for value in observed)),
        lengths=tuple((float(value.item()) for value in lengths)),
    )


def calibration_bucket(
    signed_error: float, *, expand_threshold: float, shrink_threshold: float
) -> str:
    if expand_threshold >= shrink_threshold:
        raise ValueError("expand_threshold must be below shrink_threshold.")
    if signed_error <= float(expand_threshold):
        return "expand"
    if signed_error >= float(shrink_threshold):
        return "shrink"
    return "default"


def teacher_kl(
    student_logits: Sequence[torch.Tensor], teacher_logits: Sequence[torch.Tensor]
) -> torch.Tensor:
    if not student_logits or len(student_logits) != len(teacher_logits):
        raise ValueError("Student and teacher estimators must align.")
    terms = []
    for student, teacher in zip(student_logits, teacher_logits, strict=True):
        teacher_log = teacher.detach().float().log_softmax(dim=-1)
        teacher_probability = teacher_log.exp()
        student_log = student.float().log_softmax(dim=-1)
        terms.append(
            (teacher_probability * (teacher_log - student_log)).sum(dim=-1).mean()
        )
    return torch.stack(terms).mean()


@dataclass(frozen=True)
class SpecialistLoss:
    total: torch.Tensor
    nll: torch.Tensor
    crps: torch.Tensor
    source_kl: torch.Tensor
    owned: bool


def sparse_specialist_loss(
    *,
    student_logits: Sequence[torch.Tensor],
    source_logits: Sequence[torch.Tensor],
    target: torch.Tensor,
    criterion: BarDistribution,
    owned: bool,
    crps_weight: float,
    owned_kl_weight: float,
    off_task_kl_weight: float,
) -> SpecialistLoss:
    kl = teacher_kl(student_logits, source_logits)
    if owned:
        nll = torch.stack(
            [criterion(logits, target).mean() for logits in student_logits]
        ).mean()
        crps = midpoint_crps(ensemble_logits(student_logits), target, criterion)
        total = nll + float(crps_weight) * crps + float(owned_kl_weight) * kl
    else:
        nll = torch.zeros((), device=kl.device, dtype=kl.dtype)
        crps = torch.zeros((), device=kl.device, dtype=kl.dtype)
        total = float(off_task_kl_weight) * kl
    return SpecialistLoss(total=total, nll=nll, crps=crps, source_kl=kl, owned=owned)


