"""Typed 128-coordinate value codes for the first V11 experiment."""

from dataclasses import dataclass
from math import comb, isfinite
from typing import Literal, Protocol

import torch
from torch import Tensor, nn
from torch.nn import functional as F


WIDTH = 128
Kind = Literal["numeric", "nominal", "ordinal"]


@dataclass(frozen=True)
class Column:
    kind: Kind = "numeric"
    domain: tuple[float, ...] | None = None


@dataclass(frozen=True)
class CodecSettings:
    seed: int = 11
    weight: int = 4
    max_categories: int = 256
    min_scale: float = 1e-8
    temperature: float = 1.0


@dataclass(frozen=True)
class BoundCodec:
    kind: Kind
    base: Tensor
    direction: Tensor
    center: float = 0.0
    scale: float = 1.0
    domain: Tensor | None = None
    bank: Tensor | None = None
    unknown: Tensor | None = None
    temperature: float = 1.0

    def category_indices(self, raw: Tensor) -> tuple[Tensor, Tensor]:
        if self.domain is None:
            raise ValueError("a numeric codec has no category indices")
        matches = raw.to(device="cpu", dtype=torch.float64).unsqueeze(-1) == self.domain
        if self.domain.numel() == 0:
            return torch.zeros_like(raw, dtype=torch.long), torch.zeros_like(raw, dtype=torch.bool)
        return matches.to(torch.long).argmax(dim=-1), matches.any(dim=-1)

    def encode(self, raw: Tensor, *, allow_unknown: bool = False) -> Tensor:
        if not bool(torch.isfinite(raw).all()):
            raise ValueError("nonfinite observed value")
        if self.kind == "numeric":
            raw = raw.to(device="cpu", dtype=torch.float64)
            z = torch.asinh((raw - self.center) / self.scale).to(self.base)
            return self.base + z.unsqueeze(-1) * self.direction

        indices, known = self.category_indices(raw)
        if not allow_unknown and not bool(known.all()):
            raise ValueError("a target class is absent from the legal support vocabulary")
        if self.bank.shape[0] == 0:
            return self.unknown.expand(*raw.shape, WIDTH).clone()
        encoded = self.bank[indices.to(self.bank.device)]
        return torch.where(known.unsqueeze(-1).to(encoded.device), encoded, self.unknown)

    def coordinate(self, code: Tensor) -> Tensor:
        return ((code - self.base) @ self.direction) / self.direction.square().sum()

    def read(self, code: Tensor) -> Tensor:
        """Return original-unit offset for regression or logits for classification."""
        if self.kind == "numeric":
            result = self.scale * torch.sinh(self.coordinate(code))
        else:
            result = (2 * (code @ self.bank.T) - self.bank.square().sum(-1)) / self.temperature
        if not bool(torch.isfinite(result).all()):
            raise FloatingPointError("nonfinite decoder output")
        return result

    def decode(self, code: Tensor) -> Tensor:
        result = self.read(code)
        if self.kind == "numeric":
            return result.to(device="cpu", dtype=torch.float64) + self.center
        return self.domain[result.argmax(dim=-1).cpu()]

    def loss(self, code: Tensor, raw_target: Tensor) -> Tensor:
        output = self.read(code)
        if self.kind == "numeric":
            # Subtract the common location before narrowing precision. It cancels
            # in the decoded error, so this is pinball in the original units.
            raw_offset = raw_target.to(device="cpu", dtype=torch.float64) - self.center
            loss = 0.5 * (output - raw_offset.to(output)).abs().mean()
        else:
            indices, known = self.category_indices(raw_target)
            if not bool(known.all()):
                raise ValueError("Query class is absent from the legal support vocabulary")
            loss = F.cross_entropy(output, indices.to(output.device))
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("nonfinite decoded loss")
        return loss


class ValueCodec(Protocol):
    def bind(self, column: Column, support: Tensor) -> BoundCodec: ...


class ConstantWeightCodec(nn.Module):
    """Provisional C(128,4) geometry without the shared value-code translation."""

    def __init__(self, settings: CodecSettings):
        super().__init__()
        self.settings = settings
        if not 1 <= settings.weight <= WIDTH // 4 or settings.max_categories < 2:
            raise ValueError("invalid codebook size or weight")
        if not isfinite(settings.min_scale) or settings.min_scale <= 0:
            raise ValueError("min_scale must be finite and positive")
        if not isfinite(settings.temperature) or settings.temperature <= 0:
            raise ValueError("temperature must be finite and positive")

        generator = torch.Generator(device="cpu").manual_seed(settings.seed)
        k = settings.weight
        if comb(WIDTH - 2 * k, k) < settings.max_categories + 1:
            raise ValueError("insufficient distinct supports for this weight and codebook size")
        tables = torch.zeros(3, settings.max_categories + 3, WIDTH, dtype=torch.float32)
        for table in tables:
            order = torch.randperm(WIDTH, generator=generator)
            table[0, order[:k]] = 1
            table[1, order[k:2*k]] = 1
            available = order[2*k:]
            supports = set()
            index = 2
            while index < table.shape[0]:
                picked = available[torch.randperm(len(available), generator=generator)[:k]]
                support = tuple(sorted(picked.tolist()))
                if support in supports:
                    continue
                supports.add(support)
                table[index, picked] = 1
                index += 1
        self.register_buffer("geometry", tables)

    def bind(self, column: Column, support: Tensor) -> BoundCodec:
        support = support.to(device="cpu", dtype=torch.float64)
        if support.ndim != 1 or not bool(torch.isfinite(support).all()):
            raise ValueError("codec support must be a finite vector")
        table = self.geometry[("numeric", "nominal", "ordinal").index(column.kind)]
        # Keep the geometry indices and seed so only the common translation changes.
        direction, unknown = table[1], table[2]
        base = torch.zeros_like(table[0])
        if column.kind == "numeric":
            center, scale = 0.0, 1.0
            if support.numel():
                q1, center, q3 = torch.quantile(
                    support, torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)
                ).tolist()
                iqr = q3 - q1
                if not isfinite(center) or not isfinite(iqr):
                    raise ValueError("numeric location or IQR is nonfinite")
                scale = max(iqr, self.settings.min_scale) if iqr > 0 else 1.0
            return BoundCodec(column.kind, base, direction, center, scale)

        if column.kind == "ordinal" and column.domain is None:
            raise ValueError("ordinal columns require an explicitly ordered schema domain")
        domain = (
            torch.unique(support)
            if column.domain is None
            else torch.tensor(column.domain, dtype=torch.float64)
        )
        count = domain.numel()
        if not bool(torch.isfinite(domain).all()) or torch.unique(domain).numel() != count:
            raise ValueError("category domain must be finite and unique")
        if count > self.settings.max_categories:
            raise ValueError("category domain exceeds the provisional codebook capacity")
        bank = base + table[3:3+count]
        if column.kind == "ordinal" and count > 1:
            rank = torch.linspace(-1, 1, count, device=bank.device, dtype=bank.dtype)
            bank = bank + rank.unsqueeze(-1) * direction
        return BoundCodec(
            column.kind, base, direction, domain=domain, bank=bank,
            unknown=base + unknown, temperature=self.settings.temperature,
        )
