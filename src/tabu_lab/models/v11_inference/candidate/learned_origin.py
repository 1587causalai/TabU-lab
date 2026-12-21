"""Opt-in V11 codec with one learned origin shared by all value types."""

from dataclasses import replace

from torch import Tensor, nn

from .codec import BoundCodec, CodecSettings, Column, ConstantWeightCodec


class SharedLearnedOriginCodec(ConstantWeightCodec):
    def __init__(self, settings: CodecSettings):
        super().__init__(settings)
        # Start at the seeded numeric origin. Leave every codebook row intact.
        self.q = nn.Parameter(self.geometry[0, 0].clone())

    def bind(self, column: Column, support: Tensor) -> BoundCodec:
        encoded = super().bind(column, support)
        if encoded.kind == "numeric":
            return replace(encoded, base=self.q)
        return replace(
            encoded,
            base=self.q,
            bank=self.q + encoded.bank,
            unknown=self.q + encoded.unknown,
        )
