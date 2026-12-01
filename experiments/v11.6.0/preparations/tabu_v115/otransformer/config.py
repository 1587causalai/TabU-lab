"""Versioned, JSON-compatible structural configuration for the v0 reference."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal

PresenceMode = Literal["identity", "scalar", "full"]


@dataclass(frozen=True)
class OTransformerConfig:
    """A head-wise QKVP host with an independent whole-carrier FFN presence.

    ``presence_mode`` changes the parameterization of both independent readouts,
    not their ownership. QKV/output have no bias. FFN is RMSNorm/GELU, dropout 0.
    """

    d_model: int = 128
    nhead: int = 4
    dim_feedforward: int = 512
    num_layers: int = 2
    tau: float = 1.0
    denominator_mass: float = 1e-8
    rms_epsilon: float = 1e-6
    presence_mode: PresenceMode = "full"

    def __post_init__(self) -> None:
        for name in ("d_model", "nhead", "dim_feedforward", "num_layers"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model % self.nhead:
            raise ValueError("d_model must be divisible by nhead")
        for name in ("tau", "denominator_mass", "rms_epsilon"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.presence_mode not in ("identity", "scalar", "full"):
            raise ValueError("presence_mode must be identity, scalar, or full")

    def to_dict(self) -> dict[str, Any]:
        """Return the complete checkpoint configuration, without runtime objects."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OTransformerConfig:
        """Reject missing/extra fields instead of guessing checkpoint defaults."""
        expected = {field.name for field in fields(cls)}
        if set(data) != expected:
            raise ValueError("configuration fields do not match this version")
        return cls(**dict(data))
