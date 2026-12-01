"""Dense head-wise QKVP reference with a fixed positive partition mass."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._module import ConfiguredModule, require_dtype, require_finite, validate_mask
from .config import OTransformerConfig
from .presence import ParticipationProjection, Presence, read_presence, read_presence_fast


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
        self.use_sdpa = False
        self.amp_bf16 = False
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
        return self._run(
            receivers,
            sources,
            source_eligible=source_eligible,
            pair_allowed=pair_allowed,
            null_mask=null_mask,
            need_weights=False,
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
        return self._run(
            receivers,
            sources,
            source_eligible=source_eligible,
            pair_allowed=pair_allowed,
            null_mask=null_mask,
            need_weights=True,
        )

    def _run(
        self,
        receivers: Tensor,
        sources: Tensor | None = None,
        *,
        source_eligible: Tensor | None = None,
        pair_allowed: Tensor | None = None,
        null_mask: Tensor | None = None,
        need_weights: bool = True,
    ) -> AttentionDiagnostics:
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
        fast_sdpa = self.use_sdpa and not need_weights
        if not fast_sdpa:
            require_finite(receivers, "receivers")
            require_finite(source, "sources")
        batch = tuple(receivers.shape[:-2])
        validate_mask(source_eligible, (*batch, source.shape[-2]), receivers, "source_eligible")
        validate_mask(
            pair_allowed, (*batch, receivers.shape[-2], source.shape[-2]), receivers, "pair_allowed"
        )
        validate_mask(null_mask, tuple(receivers.shape[:-1]), receivers, "null_mask")
        presence_fn = read_presence_fast if fast_sdpa else read_presence
        with torch.autocast(device_type=receivers.device.type, enabled=False):
            h = (
                receivers
                if null_mask is None
                else receivers.masked_fill(null_mask.unsqueeze(-1), 0)
            )
            p_r = self._heads(self.presence(h))
            rec = presence_fn(p_r, self.config.tau)
            if self_attention and source_eligible is None and pair_allowed is None:
                eligible = (
                    torch.ones(source.shape[:-1], dtype=torch.bool, device=source.device)
                    if null_mask is None
                    else ~null_mask
                )
                src = h
                sou = rec
            else:
                eligible = source_eligible
                if self_attention and null_mask is not None:
                    eligible = ~null_mask if eligible is None else (eligible & ~null_mask)
                if pair_allowed is not None:
                    # Sources forbidden for every receiver must not enter projections.
                    pair_elig = pair_allowed.any(dim=-2)
                    eligible = pair_elig if eligible is None else (eligible & pair_elig)
                if eligible is None:
                    src = source
                    eligible = torch.ones(source.shape[:-1], dtype=torch.bool, device=source.device)
                else:
                    src = source.masked_fill(~eligible.unsqueeze(-1), 0)
                if self_attention:
                    elig_h = eligible.unsqueeze(-2)
                    zero = rec.gate.new_zeros(())
                    sou = Presence(
                        torch.where(elig_h, rec.gate, zero),
                        torch.where(elig_h, rec.log_gate, zero),
                        rec.nonzero & elig_h,
                    )
                else:
                    p_s = self._heads(self.presence(src))
                    sou = presence_fn(p_s, self.config.tau)
            if fast_sdpa:
                amp_enabled = self.amp_bf16 and receivers.device.type in ("cuda", "mps")
                source_allowed = sou.nonzero & eligible.unsqueeze(-2)
                log_eta = math.log(self.config.denominator_mass)
                with torch.autocast(device_type=receivers.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    if src is h:
                        qkv = F.linear(
                            h,
                            torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0),
                        )
                        q_raw, k_raw, v_raw = qkv.chunk(3, dim=-1)
                        q, k, v = self._heads(q_raw), self._heads(k_raw), self._heads(v_raw)
                    else:
                        q = self._heads(self.q_proj(h))
                        kv = F.linear(
                            src,
                            torch.cat((self.k_proj.weight, self.v_proj.weight), dim=0),
                        )
                        k_raw, v_raw = kv.chunk(2, dim=-1)
                        k, v = self._heads(k_raw), self._heads(v_raw)
                    s_pad_extra = (8 - ((k.shape[-2] + 1) % 8)) % 8 if receivers.device.type == "cuda" else 0
                    k_ext = F.pad(k, (0, 0, 0, 1 + s_pad_extra))
                    v_ext = F.pad(v, (0, 0, 0, 1 + s_pad_extra))
                    if pair_allowed is None:
                        real_bias = torch.where(
                            source_allowed,
                            sou.log_gate,
                            sou.log_gate.new_full((), float("-inf")),
                        ).unsqueeze(-2)
                        has_source = source_allowed.any(dim=-1, keepdim=True)
                    else:
                        allowed = source_allowed.unsqueeze(-2) & pair_allowed.unsqueeze(-3)
                        real_bias = torch.where(
                            allowed,
                            sou.log_gate.unsqueeze(-2).expand_as(allowed),
                            sou.log_gate.new_full((), float("-inf")),
                        )
                        has_source = allowed.any(dim=-1)
                    attn_bias = F.pad(real_bias, (0, 1), value=log_eta)
                    if receivers.device.type == "cuda":
                        attn_bias = F.pad(attn_bias, (0, s_pad_extra), value=float("-inf"))
                    attn_bias = attn_bias.to(q.dtype)
                    if q.ndim > 4:
                        q_shape = q.shape
                        b_flat = math.prod(q_shape[:-3])
                        mixed = F.scaled_dot_product_attention(
                            q.reshape(b_flat, *q_shape[-3:]),
                            k_ext.reshape(b_flat, *k_ext.shape[-3:]),
                            v_ext.reshape(b_flat, *v_ext.shape[-3:]),
                            attn_mask=attn_bias.reshape(b_flat, *attn_bias.shape[-3:]),
                        ).reshape(q_shape)
                    else:
                        mixed = F.scaled_dot_product_attention(
                            q, k_ext, v_ext, attn_mask=attn_bias
                        )
                    gated = mixed * (rec.gate * has_source).to(mixed.dtype).unsqueeze(-1)
                    update = self.out_proj(gated.transpose(-3, -2).flatten(-2)).to(receivers.dtype)
                if null_mask is not None:
                    update = update.masked_fill(null_mask.unsqueeze(-1), 0)
                return AttentionDiagnostics(update, update.new_empty(0), rec.gate, sou.gate, has_source)
            q, k, v = (
                self._heads(self.q_proj(h)),
                self._heads(self.k_proj(src)),
                self._heads(self.v_proj(src)),
            )
            require_finite(v, "values")
            logits = (q @ k.transpose(-1, -2)) / math.sqrt(self.config.d_model // self.config.nhead)
            source_allowed = sou.nonzero & eligible.unsqueeze(-2)
            log_eta = math.log(self.config.denominator_mass)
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
