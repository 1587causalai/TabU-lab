"""Bias-free participation projections and stable zero-aware norm readouts."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._module import require_dtype, require_finite
from .config import PresenceMode


@dataclass(frozen=True)
class Presence:
    gate: Tensor
    log_gate: Tensor
    nonzero: Tensor


def read_presence(projected: Tensor, tau: float) -> Presence:
    """Read the last vector axis; log_gate uses a finite placeholder at zero.

    ``nonzero`` is exact in the current floating-point arithmetic. A positive
    source with an underflowed scalar gate still participates via log_gate.
    Callers MUST exclude zero vectors using nonzero, not the placeholder log.
    """
    require_finite(projected, "participation projection")
    nonzero = projected.ne(0).any(dim=-1)
    scale = projected.detach().abs().amax(dim=-1)
    safe_scale = torch.where(nonzero, scale, torch.ones_like(scale))
    energy = (projected / safe_scale.unsqueeze(-1)).square().sum(dim=-1)
    safe_energy = torch.where(nonzero, energy, torch.ones_like(energy))
    log_energy = 2 * safe_scale.log() + safe_energy.log()
    log_gate = -F.softplus(math.log(tau) - log_energy)
    log_gate = torch.where(nonzero, log_gate, torch.zeros_like(log_gate))
    gate = torch.where(nonzero, log_gate.exp(), torch.zeros_like(log_gate))
    return Presence(gate, log_gate, nonzero)


def fast_presence_gate(projected: Tensor, tau: float) -> Tensor:
    """Fast algebraic equivalent g = ||x||^2 / (||x||^2 + tau) for finite normal-range tensors."""
    energy = projected.square().sum(dim=-1)
    return energy / (energy + tau)


def read_presence_fast(projected: Tensor, tau: float) -> Presence:
    """Keep the direct gate and evaluate its logarithm using scaled head energy."""
    energy = projected.square().sum(dim=-1)
    nonzero = energy > 0
    gate = energy / (energy + tau)
    # Scale before taking log energy so FP32 backward avoids an intermediate 1 / energy².
    log_gate = read_presence(projected, tau).log_gate
    return Presence(gate, log_gate, nonzero)


class ParticipationProjection(nn.Module):
    """One module-owned P; a full matrix is identity initialized without RNG use."""

    def __init__(
        self,
        d_model: int,
        mode: PresenceMode,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        require_dtype(dtype)
        self.mode = mode
        self.weight: nn.Parameter | None
        self.scale: nn.Parameter | None
        if mode == "full":
            self.weight = nn.Parameter(torch.eye(d_model, device=device, dtype=dtype))
            self.register_parameter("scale", None)
        elif mode == "scalar":
            self.register_parameter("weight", None)
            self.scale = nn.Parameter(torch.ones((), device=device, dtype=dtype))
        elif mode == "identity":
            self.register_parameter("weight", None)
            self.register_parameter("scale", None)
        else:
            raise ValueError("unknown participation parameterization")

    def forward(self, x: Tensor) -> Tensor:
        if self.weight is not None:
            return F.linear(x, self.weight)
        if self.scale is not None:
            return x * self.scale
        return x
