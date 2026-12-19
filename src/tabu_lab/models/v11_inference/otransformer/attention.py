"""Dense head-wise QKVP reference with a fixed positive partition mass."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ._module import ConfiguredModule, require_dtype, require_finite, validate_mask
from .config import OTransformerConfig
from .presence import ParticipationProjection, read_presence


@dataclass(frozen=True)
class AttentionDiagnostics:
    """Real-source weights [..., H, R, S] sum to Z / (eta + Z), not one."""

    update: Tensor
    weights: Tensor
    receiver_presence: Tensor
    source_presence: Tensor
    has_source: Tensor


class OAttention(ConfiguredModule):
    """Return a gated attention *increment*, not a residual state.

    Inputs have identical batch prefixes: [..., R, d] and [..., S, d].
    source_eligible [..., S] and pair_allowed [..., R, S] use True=allowed.
    null_mask [..., R] uses True=structural Null. Omitting sources selects
    self-attention and also excludes Null positions as sources.
    """

    def __init__(
        self,
        config: OTransformerConfig | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(config or OTransformerConfig())
        require_dtype(dtype)
        d = self.config.d_model
        self.fuse_score_preparation = False
        self.q_proj = nn.Linear(d, d, bias=False, device=device, dtype=dtype)
        self.k_proj = nn.Linear(d, d, bias=False, device=device, dtype=dtype)
        self.v_proj = nn.Linear(d, d, bias=False, device=device, dtype=dtype)
        self.out_proj = nn.Linear(d, d, bias=False, device=device, dtype=dtype)
        self.presence = ParticipationProjection(
            d, self.config.presence_mode, device=device, dtype=dtype
        )
        for projection in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            nn.init.xavier_uniform_(projection.weight)

    def _heads(self, x: Tensor) -> Tensor:
        shape = (*x.shape[:-1], self.config.nhead, self.config.d_model // self.config.nhead)
        return x.reshape(shape).transpose(-3, -2)

    def forward(
        self,
        receivers: Tensor,
        sources: Tensor | None = None,
        *,
        source_eligible: Tensor | None = None,
        pair_allowed: Tensor | None = None,
        null_mask: Tensor | None = None,
    ) -> Tensor:
        return self.forward_with_diagnostics(
            receivers,
            sources,
            source_eligible=source_eligible,
            pair_allowed=pair_allowed,
            null_mask=null_mask,
        ).update

    def forward_with_diagnostics(
        self,
        receivers: Tensor,
        sources: Tensor | None = None,
        *,
        source_eligible: Tensor | None = None,
        pair_allowed: Tensor | None = None,
        null_mask: Tensor | None = None,
    ) -> AttentionDiagnostics:
        """Like forward, additionally retaining weights/gates for explicit probes."""
        self_attention = sources is None
        source = receivers if sources is None else sources
        require_dtype(receivers.dtype)
        if (
            receivers.ndim < 2
            or source.ndim != receivers.ndim
            or receivers.shape[:-2] != source.shape[:-2]
            or receivers.shape[-1] != self.config.d_model
            or source.shape[-1] != self.config.d_model
            or source.dtype != receivers.dtype
            or source.device != receivers.device
        ):
            raise ValueError("expected matching [..., R, d] / [..., S, d] tensors")
        if (
            receivers.dtype != self.q_proj.weight.dtype
            or receivers.device != self.q_proj.weight.device
        ):
            raise ValueError("input and module device/dtype must match")
        require_finite(receivers, "receivers")
        require_finite(source, "sources")
        batch = tuple(receivers.shape[:-2])
        validate_mask(source_eligible, (*batch, source.shape[-2]), receivers, "source_eligible")
        validate_mask(
            pair_allowed, (*batch, receivers.shape[-2], source.shape[-2]), receivers, "pair_allowed"
        )
        validate_mask(null_mask, tuple(receivers.shape[:-1]), receivers, "null_mask")
        with torch.autocast(device_type=receivers.device.type, enabled=False):
            h = (
                receivers
                if null_mask is None
                else receivers.masked_fill(null_mask.unsqueeze(-1), 0)
            )
            eligible = (
                torch.ones(source.shape[:-1], dtype=torch.bool, device=source.device)
                if source_eligible is None
                else source_eligible
            )
            if self_attention and null_mask is not None:
                eligible = eligible & ~null_mask
            if pair_allowed is not None:
                # Sources forbidden for every receiver must not enter projections.
                eligible = eligible & pair_allowed.any(dim=-2)
            src = source.masked_fill(~eligible.unsqueeze(-1), 0)
            p_r = self._heads(self.presence(h))
            p_s = (
                p_r.masked_fill(~eligible.unsqueeze(-2).unsqueeze(-1), 0)
                if self_attention
                else self._heads(self.presence(src))
            )
            rec, sou = read_presence(p_r, self.config.tau), read_presence(p_s, self.config.tau)
            q, k, v = (
                self._heads(self.q_proj(h)),
                self._heads(self.k_proj(src)),
                self._heads(self.v_proj(src)),
            )
            require_finite(v, "values")
            logits = (q @ k.transpose(-1, -2)) / math.sqrt(self.config.d_model // self.config.nhead)
            source_allowed = sou.nonzero & eligible.unsqueeze(-2)
            log_eta = math.log(self.config.denominator_mass)
            if (
                self.fuse_score_preparation and pair_allowed is None
                and logits.is_cuda and logits.dtype == torch.float32
                and logits.ndim == 4 and logits.is_contiguous() and logits.numel()
            ):
                from .fused_scores import prepare_scores

                prepared, bad = prepare_scores(
                    logits, sou.log_gate.contiguous(), source_allowed.contiguous(), log_eta
                )
                require_finite(torch.where(bad.any(), torch.inf, 0.0), "allowed attention logits")
                has_source = source_allowed.any(dim=-1, keepdim=True).expand(logits.shape[:-1])
            else:
                logits = logits + sou.log_gate.unsqueeze(-2)
                allowed = source_allowed.unsqueeze(-2).expand(*logits.shape)
                if pair_allowed is not None:
                    allowed = allowed & pair_allowed.unsqueeze(-3)
                require_finite(logits.masked_fill(~allowed, 0), "allowed attention logits")
                has_source = allowed.any(dim=-1)
                masked = logits.masked_fill(~allowed, -torch.inf)
                reference_logit = masked.new_full((*masked.shape[:-1], 1), log_eta)
                prepared = torch.cat((masked, reference_logit), dim=-1)
            weights = prepared.softmax(dim=-1)[..., :-1]
            mixed = weights @ v
            gated = mixed * (rec.gate * has_source).unsqueeze(-1)
            update = self.out_proj(gated.transpose(-3, -2).flatten(-2))
            if null_mask is not None:
                update = update.masked_fill(null_mask.unsqueeze(-1), 0)
            require_finite(update, "attention update")
            return AttentionDiagnostics(update, weights, rec.gate, sou.gate, has_source)
