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
from .presence import ParticipationProjection, fast_presence_gate, read_presence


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
        self.attn_norm_gain = nn.Parameter(torch.ones(cfg.d_model, device=device, dtype=dtype))
        self.norm_gain = nn.Parameter(torch.ones(cfg.d_model, device=device, dtype=dtype))
        self.amp_bf16 = False
        self.ffn_in = nn.Linear(cfg.d_model, cfg.dim_feedforward, device=device, dtype=dtype)
        self.ffn_out = nn.Linear(cfg.dim_feedforward, cfg.d_model, device=device, dtype=dtype)
        for projection in (self.ffn_in, self.ffn_out):
            nn.init.xavier_uniform_(projection.weight)
            nn.init.zeros_(projection.bias)

    def _zero_rmsnorm(self, x: Tensor, gain: Tensor) -> Tensor:
        if self.attention.use_sdpa:
            return F.rms_norm(x, (x.shape[-1],), weight=gain, eps=self.config.rms_epsilon)
        # A detached scale stabilizes RMSNorm without altering its derivative,
        # and adding eps^2 inside sqrt keeps exact zero vectors at exact zero
        # with finite gradients in both eager PyTorch and TorchInductor.
        scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
        scaled = x / scale
        epsilon_root = math.sqrt(self.config.rms_epsilon)
        if epsilon_root < 1 / torch.finfo(x.dtype).max:
            raise ValueError("RMS epsilon square root is too small for this dtype")
        eps_term = (epsilon_root / scale) * math.sqrt(x.shape[-1])
        denominator = torch.sqrt(scaled.square().sum(dim=-1, keepdim=True) + eps_term.square())
        return (scaled / denominator) * math.sqrt(x.shape[-1]) * gain

    def forward(
        self,
        receivers: Tensor,
        sources: Tensor | None = None,
        *,
        source_eligible: Tensor | None = None,
        pair_allowed: Tensor | None = None,
        null_mask: Tensor | None = None,
    ) -> Tensor:
        fast = self.attention.use_sdpa
        with torch.autocast(device_type=receivers.device.type, enabled=False):
            h = (
                receivers
                if null_mask is None
                else receivers.masked_fill(null_mask.unsqueeze(-1), 0)
            )
            r_in = self._zero_rmsnorm(h if fast else receivers, self.attn_norm_gain)
            s_in = None if sources is None else self._zero_rmsnorm(sources, self.attn_norm_gain)
        delta = cast(
            Tensor,
            self.attention(
                r_in,
                s_in,
                source_eligible=source_eligible,
                pair_allowed=pair_allowed,
                null_mask=None if fast else null_mask,
            ),
        )
        with torch.autocast(device_type=receivers.device.type, enabled=False):
            r = h + delta
            if not fast:
                require_finite(r, "attention residual")
                gate = read_presence(self.ffn_presence(r), self.config.tau).gate
            else:
                gate = fast_presence_gate(self.ffn_presence(r), self.config.tau)
            normalized = self._zero_rmsnorm(r, self.norm_gain)
            if self.amp_bf16 and receivers.device.type in ("cuda", "mps"):
                with torch.autocast(device_type=receivers.device.type, dtype=torch.bfloat16, enabled=True):
                    ff = cast(Tensor, self.ffn_out(F.gelu(self.ffn_in(normalized), approximate="none"))).to(receivers.dtype)
            else:
                ff = cast(Tensor, self.ffn_out(F.gelu(self.ffn_in(normalized), approximate="none")))
            if not fast:
                require_finite(ff, "FFN branch")
            result = r + gate.unsqueeze(-1) * ff
            if not fast and null_mask is not None:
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
