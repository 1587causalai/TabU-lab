"""Context-fitted three-line V11.5 value geometry."""
from hashlib import blake2b
from math import frexp, isfinite, ldexp, log, sqrt

import torch
from torch import nn
from torch.nn import functional as F

from .encoding import Numeric, check_values
from .round import WIDTH


SHARED_ASINH = "shared_median_iqr_asinh"
SHARED_LINEAR = "shared_median_iqr_linear"
LEGACY_SMOOTH = "realmlp_iqr_smooth3"


def fp32_coordinate(z):
    coordinate = z.float()
    if not torch.isfinite(coordinate).all():
        raise ValueError("standardized numeric coordinate exceeds the finite FP32 range")
    return coordinate


class AffineScale:
    """Fit on CPU in FP64; express center and width in power-of-two units."""
    kind = "numeric"
    domain = None

    def standardize(self, raw):
        check_values(raw)
        return ((Numeric._double(raw) / self.unit - self.anchor) - self.center_delta) / self.width

    def restore(self, z):
        z = z.cpu().double()
        return (self.anchor + (self.center_delta + z * self.width)) * self.unit

    transform = standardize
    target_coordinate = standardize


class NumericScale(AffineScale):
    """Legacy mean/std target or mean/std input with a ±20 guard."""
    def __init__(self, visible):
        check_values(visible)
        values = Numeric._double(visible)
        self.unit, self.anchor, self.center_delta, self.width = 1., 0., 0., 1.
        if not len(values):
            return
        lo, hi = values.min().item(), values.max().item()
        if lo == hi:
            self.anchor = lo
            return
        # Rescale by an exact power of two before subtracting opposite extremes.
        # Keep the mean displacement separate to retain small variations at a large offset.
        self.unit = ldexp(1., frexp(max(abs(lo), abs(hi)))[1] - 1)
        self.anchor = lo / self.unit
        delta = values / self.unit - self.anchor
        self.center_delta = delta.mean().item()
        self.width = (delta - self.center_delta).square().mean().sqrt().item()

    def transform(self, raw):
        return self.standardize(raw).clamp(-20, 20)


class RobustNumericScale(AffineScale):
    """Shared linear coordinate with an IQR, half-range, or unit scale."""

    def __init__(self, visible):
        check_values(visible)
        self.unit, self.anchor, self.center_delta, self.width = 1., 0., 0., 1.
        self.constant = False
        if not len(visible):
            return  # TabU's no-evidence convention: m=0 and s=1.
        values = Numeric._double(visible).sort().values
        last = len(values) - 1
        lo, hi = values[last // 4].item(), values[(3 * last + 3) // 4].item()
        # A zero-width central interval has identical quartiles. Use the extrema
        # only on that path, so an extreme tail cannot reduce quartile precision.
        use_half_range = lo == hi
        if use_half_range:
            lo, hi = values[0].item(), values[-1].item()
            if lo == hi:
                self.anchor = lo
                self.constant = True
                return
        self.unit = ldexp(1., frexp(max(abs(lo), abs(hi)))[1] - 1)
        self.anchor = values[last // 2].item() / self.unit

        def quantile_delta(quarter):
            index, remainder = divmod(quarter * last, 4)
            lower = values[index].item() / self.unit - self.anchor
            if remainder == 0:
                return lower
            upper = values[index + 1].item() / self.unit - self.anchor
            return lower + (remainder / 4) * (upper - lower)

        self.center_delta = quantile_delta(2)
        if use_half_range:
            self.width = (hi / self.unit - lo / self.unit) / 2
        else:
            self.width = quantile_delta(3) - quantile_delta(1)


class AsinhNumericScale(RobustNumericScale):
    """Same robust scale for X and y; compress only the coordinate sent to Ridge/dynamics."""

    def transform(self, raw):
        z = self.standardize(raw)
        encoded = z.asinh()
        # A finite value divided by a tiny IQR can exceed even FP64. On that
        # tail asinh(z) = sign(z) * log(2*abs(z)) to machine precision.
        extreme = ~torch.isfinite(z)
        if extreme.any():
            values = Numeric._double(raw)[extreme]
            center = (self.anchor + self.center_delta) * self.unit
            magnitude = values.abs().clamp_min(abs(center))
            difference = values / magnitude - center / magnitude
            log_ratio = magnitude.log() + difference.abs().log() - log(self.unit) - log(self.width)
            encoded[extreme] = difference.sign() * (log(2.) + log_ratio)
        return encoded

    target_coordinate = transform


class RealMLPInputScale(RobustNumericScale):
    """Compatibility with checkpoints that smooth-clipped numeric covariates."""
    def transform(self, raw):
        if self.constant:
            check_values(raw)
            return torch.zeros_like(Numeric._double(raw))
        z = self.standardize(raw)
        # z / hypot(1, z/3) also handles large finite z without squaring it.
        # A finite Query divided by a tiny Context scale may overflow before clipping.
        clipped = z / torch.hypot(torch.ones_like(z), z / 3)
        return torch.where(torch.isinf(z), 3 * z.sign(), clipped)


def _category_frame(count, seed):
    """V11.4 Helmert simplex with a local Haar rotation in the final 112 coordinates."""
    dim = WIDTH - 16
    rng = torch.Generator(device="cpu").manual_seed(seed)
    if count <= 1:
        return torch.zeros(count, dim, dtype=torch.float32)
    if count > dim + 1:
        points = torch.randn(count, dim, generator=rng, dtype=torch.float32)
        return 2 * F.normalize(points - points.mean(0), dim=1)
    helmert = torch.zeros(count, count - 1, dtype=torch.float64)
    for j in range(count - 1):
        norm = sqrt((j + 1) * (j + 2))
        helmert[:j + 1, j] = 1 / norm
        helmert[j + 1, j] = -(j + 1) / norm
    q, r = torch.linalg.qr(torch.randn(dim, count - 1, generator=rng, dtype=torch.float64))
    q = q * torch.where(r.diag() >= 0, 1., -1.)
    return ((2 * sqrt(count / (count - 1))) * (helmert @ q.T)).float()


class CategoryCodes:
    def __init__(self, column, visible, seed):
        check_values(visible)
        seen = set(visible.tolist())
        self.domain = tuple(sorted(seen) if column.domain is None else column.domain)
        self.kind = "ordinal" if column.kind == "ordinal" and column.domain is not None else "nominal"
        self.lookup = {v: i for i, v in enumerate(self.domain)}
        if len(self.lookup) != len(self.domain) or not all(map(isfinite, self.domain)):
            raise ValueError("categorical schema must contain distinct finite identifiers")
        self.seen = seen.intersection(self.lookup)
        # External category IDs only index the frame. A supplied schema key
        # makes the rotation column-specific without depending on column order.
        name = getattr(column, "nominal_rank_key", None)
        if name is not None and not isinstance(name, str):
            raise TypeError("expected a string column key")
        if name is not None:
            digest = blake2b(name.encode("utf-8"), key=seed.to_bytes(8, "little"), digest_size=8).digest()
            seed = int.from_bytes(digest, "little")
        self.frame = _category_frame(len(self.domain), seed)

    def indices(self, raw):
        check_values(raw)
        try:
            return torch.tensor([self.lookup[v] for v in raw.tolist()], dtype=torch.long)
        except KeyError as exc:
            raise ValueError("target class outside the fitted candidate vocabulary; supply its legal schema") from exc


class ThreeLineCodec(nn.Module):
    def __init__(self, seed, flow):
        super().__init__()
        self.seed = seed
        self.flow = flow
        self.numeric_encoding = SHARED_ASINH
        # Distinct nonzero origins. The two fixed norm-2 directions each occupy four coordinates.
        axes = torch.zeros(4, WIDTH, dtype=torch.float32)
        for i in range(4):
            axes[i, 4*i:4*i+4] = 1.
        self.q_cat = nn.Parameter(axes[0].clone())
        self.q_num = nn.Parameter(axes[1].clone())
        self.register_buffer("d_ord", axes[2].clone())
        self.register_buffer("d_num", axes[3].clone())

    def bind(self, column, visible, *, target=False):
        if column.kind == "numeric":
            if column.domain is not None:
                raise ValueError("numeric scale is fitted from Context")
            if self.numeric_encoding == SHARED_ASINH:
                return AsinhNumericScale(visible)
            if self.numeric_encoding == SHARED_LINEAR:
                return RobustNumericScale(visible)
            if self.numeric_encoding == LEGACY_SMOOTH and not target:
                return RealMLPInputScale(visible)
            return NumericScale(visible)
        if column.kind not in ("ordinal", "nominal"):
            raise ValueError(f"unsupported column type {column.kind}")
        return CategoryCodes(column, visible, self.seed)

    def _category_codes(self, rule, ids):
        codes = self.q_cat + F.pad(rule.frame[ids].to(self.q_cat), (16, 0))
        if rule.kind == "ordinal" and len(rule.domain) > 1:
            rho = 2 * ids.to(self.d_ord) / (len(rule.domain) - 1) - 1
            codes = codes + rho[:, None] * self.d_ord
        return codes

    def numeric_code(self, z):
        z = fp32_coordinate(z)
        return self.q_num + z.to(self.d_num)[:, None] * self.d_num

    def inputs(self, rule, raw):
        check_values(raw)
        if isinstance(rule, AffineScale):
            used = torch.ones_like(raw, dtype=torch.bool)
            code = self.numeric_code(rule.transform(raw))
        else:
            used = torch.tensor([v in rule.seen for v in raw.tolist()], dtype=torch.bool)
            code = self._category_codes(rule, rule.indices(raw[used]))
        return used, self.flow(code) if len(code) else code

    def targets(self, rule, raw):
        if isinstance(rule, AffineScale):
            return None, self.flow(self.numeric_code(rule.target_coordinate(raw)))
        ids = rule.indices(raw)
        bank = self._category_codes(rule, torch.arange(len(rule.domain)))
        return bank, self.flow(bank[ids.to(bank.device)])

    def inverse(self, h):
        return h if isinstance(self.flow, nn.Identity) else self.flow.inverse(h)

    def coordinate(self, e):
        return ((e - self.q_num) @ self.d_num) / 4
