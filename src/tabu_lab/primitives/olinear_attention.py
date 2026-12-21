"""Presence-decoupled O(N) zero-element linear attention (OLinearAttention) and ONorm.

Pure-PyTorch implementation with FP32 attention statistics and additive K-fold
OOF complements. The parameter layout matches TabU V21.
"""
from __future__ import annotations

import math
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _inv_softplus(val: float) -> float:
    return math.log(math.expm1(max(float(val), 1e-6)))


def _make_orthogonal_blocks(n_rows: int, dim: int, seed: int) -> Tensor:
    """Create [n_rows, dim] matrix of stacked orthonormal QR blocks scaled to unit RMS."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    blocks: list[Tensor] = []
    remaining = int(n_rows)
    while remaining > 0:
        mat = torch.randn((dim, dim), generator=g, dtype=torch.float64)
        q, r = torch.linalg.qr(mat)
        diag = torch.sign(torch.diag(r))
        diag = torch.where(diag == 0, torch.ones_like(diag), diag)
        q = q * diag.unsqueeze(0)
        take = min(remaining, dim)
        blocks.append(q[:take])
        remaining -= take
    out = torch.cat(blocks, dim=0) * math.sqrt(float(dim))
    return out.to(dtype=torch.float32).contiguous()


class ONorm(nn.Module):
    """Presence-preserving normalization:
      p(h) = ||h||_2^2 / (tau + ||h||_2^2)   (FP32)
      ONorm(h) = p(h) * gamma * h / sqrt(mean(h^2) + delta)
    Guarantees exact ONorm(0) == 0, O(alpha^2) weak-evidence shrinkage, and finite grads everywhere.
    """

    def __init__(self, dim: int, *, tau_init: float = 1.0, delta: float = 1e-4) -> None:
        super().__init__()
        self.dim = int(dim)
        self.delta = float(delta)
        self.weight = nn.Parameter(torch.ones(self.dim))
        self.tau_raw = nn.Parameter(torch.tensor(_inv_softplus(float(tau_init)), dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            sq = xf.square()
            norm2 = sq.sum(dim=-1, keepdim=True)
            tau = F.softplus(self.tau_raw.float()) + 1e-4
            p = norm2 / (tau + norm2)
            inv_rms = torch.rsqrt(sq.mean(dim=-1, keepdim=True) + self.delta)
            out = (p * xf * inv_rms) * self.weight.float()
        return out.to(dtype=x.dtype)


class OLinearAttention(nn.Module):
    """Presence-Decoupled O(N) Zero-Element Linear Attention (Def. 2.1, Thm. 3.1-3.2, Alg. 1).

    Bias-free Q/K/V projections keep Null receivers at zero. OOF readout uses
    the other folds for each Support receiver and all Support for true Queries.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        *,
        num_prototypes: int = 64,
        out_scale: float = 1.0,
        mode: Literal["A", "B"] = "A",
        delta: float = 1e-4,
        tau_init: float = 1.0,
        beta_init: float = 3.0,
        alpha_init: float = 0.05,
        tau0_init: float = 1.0,
        seed: int = 17101,
    ) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        if mode not in ("A", "B"):
            raise ValueError(f"mode must be 'A' or 'B', got {mode!r}")
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.dim // self.n_heads
        self.num_prototypes = int(num_prototypes)
        self.mode = mode
        self.delta = float(delta)

        self.q_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.k_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.v_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.o_proj = nn.Linear(self.dim, self.dim, bias=False)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=(0.02 * float(out_scale)))

        proto_init = torch.empty((self.n_heads, self.num_prototypes, self.head_dim), dtype=torch.float32)
        for hi in range(self.n_heads):
            proto_init[hi] = _make_orthogonal_blocks(self.num_prototypes, self.head_dim, int(seed) + 37 * hi)
        proto_init = proto_init / proto_init.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.prototypes = nn.Parameter(proto_init)

        self.tau_raw = nn.Parameter(torch.tensor(_inv_softplus(float(tau_init)), dtype=torch.float32))
        self.beta0_raw = nn.Parameter(
            torch.full((self.n_heads,), _inv_softplus(max(float(beta_init) - 0.1, 1e-3)), dtype=torch.float32)
        )
        eps_init = float(alpha_init) if mode == "A" else float(tau0_init)
        self.eps_raw = nn.Parameter(
            torch.full((self.n_heads,), _inv_softplus(max(eps_init - 1e-4, 1e-4)), dtype=torch.float32)
        )
        self.s_beta_raw: nn.Parameter | None = (
            nn.Parameter(torch.full((self.n_heads,), _inv_softplus(0.25), dtype=torch.float32))
            if mode == "B"
            else None
        )

        # Lightweight detached FP32 telemetry scalars updated on each forward (zero D2H sync)
        self._last_empty_mass: Tensor | None = None
        self._last_beta_mean: Tensor | None = None
        self._last_presence_mean: Tensor | None = None

    def compute_presence(self, h: Tensor) -> Tensor:
        """Outer bounded presence p(h) = ||h||^2 / (tau + ||h||^2) in [0, 1) (FP32)."""
        with torch.autocast(device_type=h.device.type, enabled=False):
            norm2 = h.float().square().sum(dim=-1)
            tau = F.softplus(self.tau_raw.float()) + 1e-4
            return norm2 / (tau + norm2)

    def _unit_prototypes(self) -> Tensor:
        c = self.prototypes.float()
        return c / (c.norm(dim=-1, keepdim=True) + 1e-8)  # [H, m, d_h]

    def _beta_for_neff(self, n_eff: Tensor) -> Tensor:
        """Per-head sharpness beta(N_eff) = beta_0 + s_beta * log(max(N_eff, 1)) ([..., H], FP32)."""
        beta0 = F.softplus(self.beta0_raw.float()) + 0.1  # [H]
        if self.s_beta_raw is None:
            return beta0.view(*((1,) * n_eff.ndim), self.n_heads).expand(*n_eff.shape, self.n_heads)
        s_beta = F.softplus(self.s_beta_raw.float())  # [H]
        log_n = torch.log(n_eff.float().clamp_min(1.0)).unsqueeze(-1)  # [..., 1]
        return beta0 + log_n * s_beta

    def _eps_den_for_neff(self, n_eff: Tensor) -> Tensor:
        """Empty-chair denominator mass: Mode A = alpha * N_eff; Mode B = tau_0 ([..., H], FP32)."""
        eps_p = F.softplus(self.eps_raw.float()) + 1e-4  # [H]
        if self.mode == "A":
            return (n_eff.float().unsqueeze(-1) * eps_p).clamp_min(1e-6)
        return eps_p.view(*((1,) * n_eff.ndim), self.n_heads).expand(*n_eff.shape, self.n_heads)

    def _sphere_dots_minus_one(self, x_proj_f: Tensor, c_hat_t: Tensor) -> Tensor:
        """Compute ``clamp_max(x_bar @ c_hat^T, 1.0) - 1.0`` in FP32.
        x_proj_f: [..., H, L, d_h], c_hat_t: [H, d_h, m] (contiguous) -> [..., H, L, m].
        """
        x_bar = x_proj_f * torch.rsqrt(x_proj_f.square().sum(dim=-1, keepdim=True) + self.delta)
        return torch.matmul(x_bar, c_hat_t).clamp_max(1.0) - 1.0

    def _safe_sphere_phi(self, x_proj_f: Tensor, beta: Tensor, c_hat: Tensor) -> Tensor:
        """Safe sphere x_bar = x / sqrt(||x||^2 + delta) -> shifted spherical prototype map in (0, 1].
        x_proj_f: [..., H, L, d_h], beta: [..., H], c_hat: [H, m, d_h] -> [..., H, L, m].
        """
        dots_m1 = self._sphere_dots_minus_one(x_proj_f, c_hat.transpose(-1, -2).contiguous())
        return torch.exp(beta[..., None, None] * dots_m1)

    def effective_unnorm_weight(self, q_in: Tensor, kv_in: Tensor) -> Tensor:
        """Compute effective unnormalized pairwise weight alpha_tilde_{ij} = p_i p_j phi(q_bar_i)^T phi(k_bar_j)
        [B, H, L_q, L_k] in FP32 (diagnostic/verification helper for blind-twins Contract #3).
        """
        b, lq, _ = q_in.shape
        lk = kv_in.shape[1]
        q_raw = self.q_proj(q_in)
        k_raw = self.k_proj(kv_in)
        with torch.autocast(device_type=q_in.device.type, enabled=False):
            p_q = self.compute_presence(q_in)  # [B, L_q]
            p_k = p_q if kv_in is q_in else self.compute_presence(kv_in)  # [B, L_k]
            qf = q_raw.float().view(b, lq, self.n_heads, self.head_dim).transpose(1, 2)
            kf = k_raw.float().view(b, lk, self.n_heads, self.head_dim).transpose(1, 2)
            c_hat_t = self._unit_prototypes().transpose(-1, -2).contiguous()
            beta = self._beta_for_neff(p_k.sum(dim=-1))  # [B, H]
            phi_q = torch.exp(beta[..., None, None] * self._sphere_dots_minus_one(qf, c_hat_t))
            phi_k = torch.exp(beta[..., None, None] * self._sphere_dots_minus_one(kf, c_hat_t))
            k_dir = torch.matmul(phi_q, phi_k.transpose(-1, -2))  # [B, H, L_q, L_k]
            return (p_q[:, None, :, None] * p_k[:, None, None, :]) * k_dir

    def compute_stats(
        self,
        kv_in: Tensor,
        *,
        key_valid: Tensor | None = None,
        v_in: Tensor | None = None,
        v_override: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Single O(N) pass compressing kv_in [B, L_k, D] into FP32 sufficient stats (S_val, z_norm, n_eff)."""
        b, lk, _ = kv_in.shape
        if v_override is not None:
            k_raw = self.k_proj(kv_in)
            v_raw = v_override
        elif v_in is not None:
            k_raw = self.k_proj(kv_in)
            v_raw = self.v_proj(v_in)
        else:
            kv_w = torch.cat((self.k_proj.weight, self.v_proj.weight), dim=0)
            k_raw, v_raw = F.linear(kv_in, kv_w).chunk(2, dim=-1)
        with torch.autocast(device_type=kv_in.device.type, enabled=False):
            p_k = self.compute_presence(kv_in)  # [B, L_k]
            if key_valid is not None:
                p_k = torch.where(key_valid, p_k, torch.zeros_like(p_k))
            n_eff = p_k.sum(dim=-1)  # [B]
            kf = k_raw.float().view(b, lk, self.n_heads, self.head_dim).transpose(1, 2)
            vf = v_raw.float().view(b, lk, self.n_heads, self.head_dim).transpose(1, 2)
            c_hat_t = self._unit_prototypes().transpose(-1, -2).contiguous()
            beta = self._beta_for_neff(n_eff)  # [B, H]
            phi_k = torch.exp(beta[..., None, None] * self._sphere_dots_minus_one(kf, c_hat_t))
            w_phi_k = phi_k * p_k[:, None, :, None]  # exact 0 when p_k == 0!
            S_val = torch.matmul(w_phi_k.transpose(-1, -2), vf)  # [B, H, m, d_h]
            z_norm = w_phi_k.sum(dim=-2)  # [B, H, m]
            return S_val, z_norm, n_eff

    def readout_from_stats(
        self,
        q_in: Tensor,
        S_val: Tensor,
        z_norm: Tensor,
        n_eff: Tensor,
    ) -> Tensor:
        """O(L_q * m * d_h) query readout from cached FP32 sufficient stats (S_val, z_norm, n_eff)."""
        b, lq, _ = q_in.shape
        q_raw = self.q_proj(q_in)
        with torch.autocast(device_type=q_in.device.type, enabled=False):
            p_q = self.compute_presence(q_in)  # [B, L_q]
            qf = q_raw.float().view(b, lq, self.n_heads, self.head_dim).transpose(1, 2)
            c_hat_t = self._unit_prototypes().transpose(-1, -2).contiguous()
            beta = self._beta_for_neff(n_eff)  # [B, H]
            phi_q = torch.exp(beta[..., None, None] * self._sphere_dots_minus_one(qf, c_hat_t))
            eps_den = self._eps_den_for_neff(n_eff)  # [B, H]
            S_f = S_val.float()
            z_f = z_norm.float()
            num = torch.matmul(phi_q, S_f)  # [B, H, L_q, d_h]
            k_mass = (phi_q * z_f.unsqueeze(-2)).sum(dim=-1)  # [B, H, L_q] >= 0
            denom = eps_den[:, :, None] + k_mass  # [B, H, L_q] > 0
            y = p_q[:, None, :, None] * (num / denom.unsqueeze(-1))  # exact 0 when p_q == 0!
            self._last_empty_mass = (eps_den[:, :, None] / denom).mean().detach()
            self._last_beta_mean = beta.mean().detach()
            self._last_presence_mean = p_q.mean().detach()
            y_flat = y.transpose(1, 2).contiguous().view(b, lq, self.dim)
        return self.o_proj(y_flat.to(dtype=q_in.dtype))

    def forward(
        self,
        q_in: Tensor,
        kv_in: Tensor,
        *,
        key_valid: Tensor | None = None,
        v_in: Tensor | None = None,
        v_override: Tensor | None = None,
    ) -> Tensor:
        b, lq, _ = q_in.shape
        lk = kv_in.shape[1]
        is_self = q_in is kv_in
        if is_self and v_in is None and v_override is None:
            qkv_w = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0)
            q_raw, k_raw, v_raw = F.linear(q_in, qkv_w).chunk(3, dim=-1)
        else:
            q_raw = self.q_proj(q_in)
            if v_override is not None:
                k_raw = self.k_proj(kv_in)
                v_raw = v_override
            elif v_in is not None:
                k_raw = self.k_proj(kv_in)
                v_raw = self.v_proj(v_in)
            else:
                kv_w = torch.cat((self.k_proj.weight, self.v_proj.weight), dim=0)
                k_raw, v_raw = F.linear(kv_in, kv_w).chunk(2, dim=-1)

        with torch.autocast(device_type=q_in.device.type, enabled=False):
            p_k = self.compute_presence(kv_in)
            p_q = p_k if is_self else self.compute_presence(q_in)
            if key_valid is not None:
                p_k = torch.where(key_valid, p_k, torch.zeros_like(p_k))
            n_eff = p_k.sum(dim=-1)
            qf = q_raw.float().view(b, lq, self.n_heads, self.head_dim).transpose(1, 2)
            kf = k_raw.float().view(b, lk, self.n_heads, self.head_dim).transpose(1, 2)
            vf = v_raw.float().view(b, lk, self.n_heads, self.head_dim).transpose(1, 2)
            c_hat_t = self._unit_prototypes().transpose(-1, -2).contiguous()
            beta = self._beta_for_neff(n_eff)
            phi_k = torch.exp(beta[..., None, None] * self._sphere_dots_minus_one(kf, c_hat_t))
            phi_q = torch.exp(beta[..., None, None] * self._sphere_dots_minus_one(qf, c_hat_t))
            w_phi_k = phi_k * p_k[:, None, :, None]
            S_val = torch.matmul(w_phi_k.transpose(-1, -2), vf)
            z_norm = w_phi_k.sum(dim=-2)
            eps_den = self._eps_den_for_neff(n_eff)
            num = torch.matmul(phi_q, S_val)
            k_mass = (phi_q * z_norm.unsqueeze(-2)).sum(dim=-1)
            denom = eps_den[:, :, None] + k_mass
            y = p_q[:, None, :, None] * (num / denom.unsqueeze(-1))
            self._last_empty_mass = (eps_den[:, :, None] / denom).mean().detach()
            self._last_beta_mean = beta.mean().detach()
            self._last_presence_mean = p_q.mean().detach()
            y_flat = y.transpose(1, 2).contiguous().view(b, lq, self.dim)
        return self.o_proj(y_flat.to(dtype=q_in.dtype))

    @staticmethod
    def _sum_other_folds(stats: Tensor) -> Tensor:
        # A fold's complement uses only earlier and later folds, even if the excluded sum overflowed.
        zero = torch.zeros_like(stats[:1])
        prefix = stats[:-1].cumsum(dim=0)
        suffix = stats[1:].flip((0,)).cumsum(dim=0).flip((0,))
        return torch.cat((zero, prefix), dim=0) + torch.cat((suffix, zero), dim=0)

    @staticmethod
    def _oof_readout(
        phi: Tensor, S_comp: Tensor, z_comp: Tensor, fid: Tensor
    ) -> tuple[Tensor, Tensor]:
        num_all = torch.matmul(phi.unsqueeze(0), S_comp)
        km_all = torch.einsum("bhnm,kbhm->kbhn", phi, z_comp)
        batch, heads, rows, width = num_all.shape[1:]
        idx = fid.view(1, 1, 1, rows).expand(1, batch, heads, rows)
        num = num_all.gather(0, idx.unsqueeze(-1).expand(-1, -1, -1, -1, width))
        return num.squeeze(0), km_all.gather(0, idx).squeeze(0)

    def forward_oof_kfold(
        self,
        q_in: Tensor,
        kv_in: Tensor,
        fold_id: Tensor,
        n_folds: int,
        *,
        v_in: Tensor | None = None,
        v_override: Tensor | None = None,
        return_fold_stats: bool = False,
        return_full_stats: bool = False,
        fold_counts: tuple[int, ...] | list[int] | None = None,
    ) -> Any:
        """Pure-Addition O(N) K-Fold OOF O-LinearAttention (Algorithm 1, Thm. 3.2).

        Inputs are ``[N, D]`` or ``[B, N, D]``. The first ``n_s`` receivers align
        with the ``n_s`` sources and share their 1-D integer ``fold_id``. IDs are
        in ``[0, n_folds)``. Remaining
        receivers are true Queries. The same partition applies across the batch.
        Fold isolation assumes finite inputs and projected keys/values.

        CPU IDs enable a batched fast path for equal-sized folds; supplied
        ``fold_counts`` must match them. With accelerator IDs, the optional counts
        are checked for shape and total only, and fold assignments always come
        from the device IDs. This avoids reading device metadata on the host.
        """
        if q_in.ndim not in (2, 3) or kv_in.ndim != q_in.ndim:
            raise ValueError("q_in and kv_in must both be 2D or both be 3D")
        was_2d = q_in.ndim == 2
        if was_2d:
            q_b = q_in.unsqueeze(0)
            kv_b = kv_in.unsqueeze(0)
            vi_b = None if v_in is None else v_in.unsqueeze(0)
            vo_b = None if v_override is None else v_override.unsqueeze(0)
        else:
            q_b = q_in
            kv_b = kv_in
            vi_b = v_in
            vo_b = v_override

        b_sz, n_tot, _ = q_b.shape
        n_s = kv_b.shape[1]
        n_q = n_tot - n_s
        dev = kv_b.device

        if n_folds < 1:
            raise ValueError("n_folds must be positive")
        if fold_id.shape != (n_s,) or fold_id.is_floating_point() or fold_id.is_complex():
            raise ValueError("fold_id must contain one integer ID per support row")
        if n_q < 0:
            raise ValueError("q_in must contain all support receivers before true queries")
        if fold_counts is not None and (
            len(fold_counts) != n_folds
            or any(type(count) is not int or count < 0 for count in fold_counts)
            or sum(fold_counts) != n_s
        ):
            raise ValueError("fold_counts must contain n_folds nonnegative integers summing to n_s")
        fid_cpu = fold_id.to(dtype=torch.long) if fold_id.device.type == "cpu" else None
        counts = None
        if fid_cpu is not None:
            if ((fid_cpu < 0) | (fid_cpu >= n_folds)).any():
                raise ValueError("fold IDs must be in [0, n_folds)")
            counts = torch.bincount(fid_cpu, minlength=n_folds).tolist()
            if fold_counts is not None and list(fold_counts) != counts:
                raise ValueError("fold_counts does not match fold_id")
        fid = fold_id.to(device=dev, dtype=torch.long)

        q_raw = self.q_proj(q_b)
        if vo_b is not None:
            k_raw = self.k_proj(kv_b)
            v_raw = vo_b
        elif vi_b is not None:
            k_raw = self.k_proj(kv_b)
            v_raw = self.v_proj(vi_b)
        else:
            kv_w = torch.cat((self.k_proj.weight, self.v_proj.weight), dim=0)
            k_raw, v_raw = F.linear(kv_b, kv_w).chunk(2, dim=-1)

        with torch.autocast(device_type=dev.type, enabled=False):
            p_q = self.compute_presence(q_b)  # [B, N_tot]
            p_k = p_q if kv_in is q_in else self.compute_presence(kv_b)  # [B, n_s]
            qf = q_raw.float().view(b_sz, n_tot, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, N_tot, d_h]
            kf = k_raw.float().view(b_sz, n_s, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, n_s, d_h]
            vf = v_raw.float().view(b_sz, n_s, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, n_s, d_h]
            c_hat_t = self._unit_prototypes().transpose(-1, -2).contiguous()  # [H, d_h, m]

            folds = torch.arange(n_folds, device=dev)
            membership = fid[:, None] == folds
            membership_f = membership.float()
            neff_stack = torch.matmul(p_k, membership_f).transpose(0, 1)
            neff_comp = self._sum_other_folds(neff_stack)
            need_full = n_q > 0 or return_full_stats
            if need_full:
                neff_full = neff_stack.sum(dim=0)

            if self.s_beta_raw is None:
                # Mode A (s_beta == 0): shared fixed beta0 -> accumulate each fold once!
                beta_fixed = self._beta_for_neff(p_k.new_ones((b_sz,)))  # [B, H]
                phi_k = torch.exp(beta_fixed[..., None, None] * self._sphere_dots_minus_one(kf, c_hat_t))
                phi_q = torch.exp(beta_fixed[..., None, None] * self._sphere_dots_minus_one(qf, c_hat_t))
                w_k = phi_k * p_k[:, None, :, None]  # [B, H, n_s, m]
                phi_q_sup = phi_q[:, :, :n_s, :]  # [B, H, n_s, m]
                eps_comp = self._eps_den_for_neff(neff_comp)  # [K, B, H]

                layout = None
                if counts is not None and counts[0] > 0 and all(c == counts[0] for c in counts):
                    perm = fid.argsort(stable=True)
                    restore = torch.empty_like(perm).scatter(0, perm, torch.arange(n_s, device=dev))
                    layout = (perm.view(n_folds, counts[0]), restore)

                if layout is None:
                    S_stack = torch.stack([
                        torch.matmul(
                            (w_k * in_fold[None, None, :, None]).transpose(-1, -2),
                            vf,
                        )
                        for in_fold in membership.unbind(1)
                    ])
                    z_stack = torch.einsum("bhnm,nk->kbhm", w_k, membership_f)
                else:
                    fold_rows, restore = layout
                    capacity = fold_rows.shape[1]

                    def pack(x: Tensor) -> Tensor:
                        width = x.shape[-1]
                        grouped = x.index_select(2, fold_rows.flatten())
                        grouped = grouped.view(b_sz, self.n_heads, n_folds, capacity, width)
                        return grouped.permute(2, 0, 1, 3, 4).contiguous()

                    w_g = pack(w_k)
                    v_g = pack(vf)
                    S_stack = torch.matmul(w_g.transpose(-1, -2), v_g)
                    z_stack = w_g.sum(dim=-2)

                S_comp = self._sum_other_folds(S_stack)
                z_comp = self._sum_other_folds(z_stack)
                if need_full:
                    S_full = S_stack.sum(dim=0)
                    z_full = z_stack.sum(dim=0)

                if layout is None:
                    num, km = self._oof_readout(phi_q_sup, S_comp, z_comp, fid)
                else:
                    q_g = pack(phi_q_sup)
                    num_g = torch.matmul(q_g, S_comp)
                    km_g = (q_g * z_comp.unsqueeze(-2)).sum(dim=-1)
                    num = num_g.permute(1, 2, 0, 3, 4).flatten(2, 3).index_select(2, restore)
                    km = km_g.permute(1, 2, 0, 3).flatten(2, 3).index_select(2, restore)
                eps_row = eps_comp.index_select(0, fid).permute(1, 2, 0)
                den = eps_row + km
                y_sup = p_q[:, :n_s][:, None, :, None] * (num / den.unsqueeze(-1))
                em_accum = (eps_row / den).detach().mean()

                if n_q > 0:
                    phi_q_qry = phi_q[:, :, n_s:, :]
                    eps_full = self._eps_den_for_neff(neff_full)
                    num_q = torch.matmul(phi_q_qry, S_full)
                    km_q = (phi_q_qry * z_full.unsqueeze(-2)).sum(dim=-1)
                    den_q = eps_full[:, :, None] + km_q
                    y_qry = p_q[:, n_s:][:, None, :, None] * (num_q / den_q.unsqueeze(-1))
                    y_all = torch.cat((y_sup, y_qry), dim=2)
                else:
                    y_all = y_sup

                self._last_empty_mass = em_accum.detach()
                self._last_beta_mean = beta_fixed.mean().detach()
                self._last_presence_mean = p_q.mean().detach()
            else:
                # Mode B (s_beta >= 0): precompute prototype dots ONCE, zero-sync pure-addition complement!
                dots_k = self._sphere_dots_minus_one(kf, c_hat_t)  # [B, H, n_s, m]
                dots_q_all = self._sphere_dots_minus_one(qf, c_hat_t)  # [B, H, N_tot, m]
                dots_q_sup = dots_q_all[:, :, :n_s, :]  # [B, H, n_s, m]

                beta_comp = self._beta_for_neff(neff_comp)  # [K, B, H]
                eps_comp = self._eps_den_for_neff(neff_comp)  # [K, B, H]
                S_comp_list: list[Tensor] = []
                z_comp_list: list[Tensor] = []
                for f in range(n_folds):
                    beta_cf = beta_comp[f]
                    p_cf = p_k.masked_fill(membership[:, f], 0.0)
                    w_cf = torch.exp(beta_cf[..., None, None] * dots_k) * p_cf[:, None, :, None]
                    S_comp_list.append(torch.matmul(w_cf.transpose(-1, -2), vf))
                    z_comp_list.append(w_cf.sum(dim=-2))

                S_comp = torch.stack(S_comp_list, dim=0)
                z_comp = torch.stack(z_comp_list, dim=0)
                beta_row = beta_comp.index_select(0, fid).permute(1, 2, 0)
                phi_q_sup = torch.exp(beta_row.unsqueeze(-1) * dots_q_sup)
                num, km = self._oof_readout(phi_q_sup, S_comp, z_comp, fid)
                eps_row = eps_comp.index_select(0, fid).permute(1, 2, 0)
                den = eps_row + km
                y_sup = p_q[:, :n_s][:, None, :, None] * (num / den.unsqueeze(-1))

                if need_full:
                    beta_full = self._beta_for_neff(neff_full)  # [B, H]
                    w_full = torch.exp(beta_full[..., None, None] * dots_k) * p_k[:, None, :, None]
                    S_full = torch.matmul(w_full.transpose(-1, -2), vf)
                    z_full = w_full.sum(dim=-2)
                if n_q > 0:
                    phi_q_qry = torch.exp(beta_full[..., None, None] * dots_q_all[:, :, n_s:, :])
                    eps_full = self._eps_den_for_neff(neff_full)
                    num_q = torch.matmul(phi_q_qry, S_full)
                    km_q = (phi_q_qry * z_full.unsqueeze(-2)).sum(dim=-1)
                    den_q = eps_full[:, :, None] + km_q
                    y_qry = p_q[:, n_s:][:, None, :, None] * (num_q / den_q.unsqueeze(-1))
                    y_all = torch.cat((y_sup, y_qry), dim=2)
                else:
                    y_all = y_sup

                self._last_empty_mass = (eps_row / den).mean().detach()
                self._last_beta_mean = beta_comp.mean().detach()
                self._last_presence_mean = p_q.mean().detach()

            y_flat = y_all.transpose(1, 2).contiguous().view(b_sz, n_tot, self.dim)
        out_b = self.o_proj(y_flat.to(dtype=q_b.dtype))
        out = out_b.squeeze(0) if was_2d else out_b
        if return_fold_stats:
            if was_2d:
                fold_stats = (S_comp.squeeze(1), z_comp.squeeze(1), neff_comp.squeeze(1))
            else:
                fold_stats = (S_comp, z_comp, neff_comp)
            if return_full_stats:
                full_stats = (
                    (S_full.squeeze(0), z_full.squeeze(0), neff_full.squeeze(0))
                    if was_2d
                    else (S_full, z_full, neff_full)
                )
                return out, fold_stats, full_stats
            return out, fold_stats
        if return_full_stats:
            full_stats = (
                (S_full.squeeze(0), z_full.squeeze(0), neff_full.squeeze(0))
                if was_2d
                else (S_full, z_full, neff_full)
            )
            return out, full_stats
        return out


__all__ = ["OLinearAttention", "ONorm"]
