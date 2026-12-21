"""Content-preserving residual blocks and a task-independent self-attention stack."""

from __future__ import annotations

import math
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._module import ConfiguredModule, require_dtype, require_finite
from .attention import OAttention
from .config import OTransformerConfig
from .presence import ParticipationProjection, read_presence


class OTransformerBlock(ConfiguredModule):
    """Attention residual followed by separately gated RMSNorm/GELU FFN."""

    def __init__(
        self,
        config: OTransformerConfig | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(config or OTransformerConfig())
        require_dtype(dtype)
        cfg = self.config
        self.attention = OAttention(cfg, device=device, dtype=dtype)
        self.ffn_presence = ParticipationProjection(
            cfg.d_model, cfg.presence_mode, device=device, dtype=dtype
        )
        self.norm_gain = nn.Parameter(torch.ones(cfg.d_model, device=device, dtype=dtype))
        self.ffn_in = nn.Linear(cfg.d_model, cfg.dim_feedforward, device=device, dtype=dtype)
        self.ffn_out = nn.Linear(cfg.dim_feedforward, cfg.d_model, device=device, dtype=dtype)
        for projection in (self.ffn_in, self.ffn_out):
            nn.init.xavier_uniform_(projection.weight)
            nn.init.zeros_(projection.bias)

    def forward(
        self,
        receivers: Tensor,
        sources: Tensor | None = None,
        *,
        source_eligible: Tensor | None = None,
        pair_allowed: Tensor | None = None,
        null_mask: Tensor | None = None,
    ) -> Tensor:
        delta = cast(
            Tensor,
            self.attention(
                receivers,
                sources,
                source_eligible=source_eligible,
                pair_allowed=pair_allowed,
                null_mask=null_mask,
            ),
        )
        with torch.autocast(device_type=receivers.device.type, enabled=False):
            h = (
                receivers
                if null_mask is None
                else receivers.masked_fill(null_mask.unsqueeze(-1), 0)
            )
            r = h + delta
            require_finite(r, "attention residual")
            gate = read_presence(self.ffn_presence(r), self.config.tau).gate
            # A detached scale stabilizes RMSNorm without altering its derivative.
            scale = r.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
            scaled = r / scale
            epsilon_root = math.sqrt(self.config.rms_epsilon)
            if epsilon_root < 1 / torch.finfo(r.dtype).max:
                raise ValueError("RMS epsilon square root is too small for this dtype")
            # Norm/hypot backward avoids the rsqrt derivative's inverse-cube
            # overflow at zero for small (but representable) epsilon.
            norm = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
            denominator = torch.hypot(norm, (epsilon_root / scale) * math.sqrt(r.shape[-1]))
            normalized = (scaled / denominator) * math.sqrt(r.shape[-1]) * self.norm_gain
            ff = cast(Tensor, self.ffn_out(F.gelu(self.ffn_in(normalized), approximate="none")))
            require_finite(ff, "FFN branch")
            result = r + gate.unsqueeze(-1) * ff
            if null_mask is not None:
                result = result.masked_fill(null_mask.unsqueeze(-1), 0)
            require_finite(result, "block output")
            return result


class OTransformer(ConfiguredModule):
    """Self-attention stack; no embedding, positions, final norm, readout or loss."""

    def __init__(
        self,
        config: OTransformerConfig | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(config or OTransformerConfig())
        self.layers = nn.ModuleList(
            OTransformerBlock(self.config, device=device, dtype=dtype)
            for _ in range(self.config.num_layers)
        )

    def forward(
        self,
        x: Tensor,
        *,
        source_eligible: Tensor | None = None,
        pair_allowed: Tensor | None = None,
        null_mask: Tensor | None = None,
    ) -> Tensor:
        for layer in self.layers:
            x = layer(
                x, source_eligible=source_eligible, pair_allowed=pair_allowed, null_mask=null_mask
            )
        return x
