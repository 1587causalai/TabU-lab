"""Seeded permutation of the four-hot domain."""
from bisect import bisect_right
from functools import lru_cache
from hashlib import blake2s
from math import comb

import torch
from torch import nn

WIDTH = 128
CAPACITY = comb(WIDTH, 4)
_CHOOSE = tuple(tuple(comb(n, k) for n in range(WIDTH)) for k in range(5))


@lru_cache(maxsize=32768)
def support(slot: int, seed: int):
    """Cycle-walk a keyed 24-bit Feistel permutation, then unrank a combination."""
    if not 0 <= slot < CAPACITY:
        raise ValueError("four-hot code space exhausted")
    key = seed.to_bytes(8, "little", signed=False)
    rank = slot
    while True:
        left, right = divmod(rank, 4096)
        for i in range(4):
            data = bytes([i]) + right.to_bytes(2, "little")
            noise = int.from_bytes(blake2s(data, key=key, digest_size=2).digest(), "little")
            left, right = right, left ^ (noise & 4095)
        rank = left * 4096 + right
        if rank < CAPACITY:
            break
    indices = []
    for k in range(4, 0, -1):
        pos = bisect_right(_CHOOSE[k], rank) - 1
        indices.append(pos)
        rank -= _CHOOSE[k][pos]
    return tuple(reversed(indices))


def four_hot(slots, seed, device="cpu"):
    positions = torch.tensor([support(s, seed) for s in slots], dtype=torch.long).reshape(-1, 4)
    codes = torch.zeros(len(positions), WIDTH, dtype=torch.float32).scatter_(1, positions, 1)
    return codes.to(device)


class ValueMap(nn.Module):
    """Untransformed four-hot mapping for the legacy raw codec."""

    def __init__(self, mode):
        super().__init__()
        if mode != "raw":
            raise ValueError("only the raw mapping is available in this snapshot")

    def forward(self, codes):
        return codes

    def encode_slots(self, slots, seed, device):
        return four_hot(slots, seed, device)

    def inverse(self, embeddings):
        return embeddings
