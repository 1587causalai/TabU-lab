"""Per-column rules fitted on visible Context or supplied schema (CPU raw units)."""
from collections import Counter
from hashlib import blake2b
import math
from random import Random
from threading import Lock

import torch

from .codebook import CAPACITY

BINS = 1000
KINDS = ("numeric", "ordinal", "nominal")


def check_values(raw):
    if raw.ndim != 1 or raw.device.type != "cpu" or raw.is_complex() or not torch.isfinite(raw).all():
        raise ValueError("expected a finite real 1D CPU tensor of visible values")


class Numeric:
    kind = "numeric"
    size = BINS

    def __init__(self, raw):
        check_values(raw)
        values = self._double(raw)
        self.values, counts = torch.unique(values, sorted=True, return_counts=True)
        self.ranks = (counts.cumsum(0) - (counts.double() + 1) / 2) / max(1, len(raw) - 1)
        if len(raw) == 1:
            self.ranks.fill_(0.5)
        self.low = self.values[0].item() if len(raw) else 0.0
        self.high = self.values[-1].item() if len(raw) else 1.0
        self.scale = 1.0 if math.isfinite(self.high - self.low) else 0.5
        self.span = self.scale * self.high - self.scale * self.low
        self.domain = None

    @staticmethod
    def _double(raw):
        values = raw.double()
        if not raw.is_floating_point() and not torch.equal(values.to(raw.dtype), raw):
            raise ValueError("numeric integer exceeds exact FP64 input precision; supply centered values")
        return values

    def indices(self, raw):
        check_values(raw)
        values = self._double(raw).clamp(self.low, self.high)
        if self.span == 0:
            return torch.zeros_like(raw, dtype=torch.long)
        fraction = (values * self.scale - self.low * self.scale) / self.span
        return (fraction * BINS).floor().long().clamp_(0, BINS - 1)

    def inputs(self, raw):
        ids = self.indices(raw)
        if not len(self.values):
            return ids, torch.full_like(raw, -1, dtype=torch.float32)
        v = self._double(raw)
        hi = torch.searchsorted(self.values, v.contiguous()).clamp_max(len(self.values) - 1)
        lo = (hi - 1).clamp_min(0)
        nearest = torch.where(v - self.values[lo] <= self.values[hi] - v, lo, hi)
        return ids, self.ranks[nearest].float()

    def from_fraction(self, f):
        if self.scale == 0.5:
            return (1 - f) * self.low + f * self.high
        return self.low + f * self.span

    @property
    def representatives(self):
        return self.from_fraction((torch.arange(BINS, dtype=torch.float64) + 0.5) / BINS)

    def mean(self, p):
        # Work in the centered fractional coordinate, retaining large original offsets.
        mass = p.to(device="cpu", dtype=torch.float64)
        centers = (torch.arange(BINS, dtype=torch.float64) + 0.5) / BINS
        return self.from_fraction(((mass @ centers) / mass.sum(-1)).clamp(0, 1))


def _nominal_rank(column, counts, seed):
    """One draw per fitted column. Neither row order nor Query enters the seed."""
    k = len(counts)
    if k <= 1:
        return 0.5
    key = getattr(column, "nominal_rank_key", None)
    if key is None:
        # Legacy anonymous columns have no stable name. Equal visible profiles
        # share a draw; an explicit schema key distinguishes such columns.
        key = ("visible", sorted((v.as_integer_ratio(), n) for v, n in counts.items()))
    else:
        if not isinstance(key, str):
            raise TypeError("nominal_rank_key must be a string")
        key = ("named", key)
    rng = Random(repr(("nominal-grid-v1", seed, key)))
    return rng.randrange(k) / (k - 1)


class Categorical:
    def __init__(self, column, raw, nominal_rank_seed=115):
        check_values(raw)
        self.kind = column.kind
        counts = Counter(raw.tolist())
        present = sorted(counts)
        if self.kind == "nominal":
            self.nominal_rank = _nominal_rank(column, counts, nominal_rank_seed)
        self.has_order = self.kind == "ordinal" and column.domain is not None
        self.domain = tuple(present if column.domain is None else column.domain)
        self.size = len(self.domain)
        if any(not math.isfinite(x) for x in self.domain) or len(set(self.domain)) != self.size:
            raise ValueError("categorical schema must contain distinct finite identifiers")
        self.known = {v: i for i, v in enumerate(self.domain)}
        for v in present:
            if v not in self.known:
                self.known[v] = len(self.known)
        if len(self.known) > CAPACITY:
            raise ValueError("four-hot code space exhausted")
        self.open_slots = {}
        self.lock = Lock()

    def indices(self, raw):
        check_values(raw)
        slots = [self.known.get(v, self.size) for v in raw.tolist()]
        if any(s >= self.size for s in slots):
            raise ValueError("target class outside the fitted candidate vocabulary; supply its legal schema")
        return torch.tensor(slots, dtype=torch.long)

    def _open_slot(self, value):
        # Common nonnegative integer IDs receive distinct slots throughout the
        # representable range. Other numeric labels use a canonical ratio digest.
        free = CAPACITY - len(self.known)
        if not free:
            raise ValueError("four-hot code space exhausted")
        n, d = value.as_integer_ratio()
        if d == 1 and 0 <= n < free:
            rank = n
        else:
            digest = blake2b(f"{n}/{d}".encode("ascii"), digest_size=8).digest()
            rank = int.from_bytes(digest, "little") % free
        return len(self.known) + rank

    def inputs(self, raw):
        check_values(raw)
        slots = []
        discoveries = {}
        with self.lock:
            for value in raw.tolist():
                slot = self.known.get(value)
                if slot is None:
                    slot = self._open_slot(value)
                    previous = discoveries.get(slot, self.open_slots.get(slot, value))
                    if previous != value:
                        raise ValueError("open-category code collision; refit with a declared vocabulary")
                    discoveries[slot] = value
                slots.append(slot)
            self.open_slots.update(discoveries)
        ids = torch.tensor(slots, dtype=torch.long)
        if self.kind == "nominal":
            ranks = torch.full_like(ids, self.nominal_rank, dtype=torch.float32)
        else:
            ranks = torch.full_like(ids, -1, dtype=torch.float32)
            if self.has_order:
                known = ids < self.size
                ranks[known] = ids[known].float() / (self.size - 1) if self.size > 1 else 0.5
        return ids, ranks


def bind(column, visible, *, nominal_rank_seed=115):
    if column.kind not in KINDS:
        raise ValueError(f"unsupported column type {column.kind}")
    if column.kind == "numeric":
        if column.domain is not None:
            raise ValueError("numeric bins are fitted from Context; numeric schema ranges are unsupported")
        return Numeric(visible)
    return Categorical(column, visible, nominal_rank_seed)


def embeddings(slots, mapping, seed, device):
    unique, inverse = torch.unique(slots, sorted=True, return_inverse=True)
    bank = mapping.encode_slots(unique.tolist(), seed, device)
    return bank[inverse.to(device)]


def tokens(rule, raw, mapping, seed, directions):
    slots, ranks = rule.inputs(raw)
    e = embeddings(slots, mapping, seed, directions.device)
    return e + ranks.to(e)[:, None] * directions[KINDS.index(rule.kind)]
