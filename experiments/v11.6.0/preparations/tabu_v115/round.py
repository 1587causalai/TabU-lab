"""V11.4 symmetric round with its Context-only source boundary exposed."""
from math import sqrt

import torch
from torch import nn

from .otransformer import OTransformerBlock, OTransformerConfig

WIDTH = 128
SUBTOKENS = 4
ROW_WIDTH = WIDTH * SUBTOKENS
SLOTS = 128


class SymmetricRound(nn.Module):
    def __init__(self, rounds):
        super().__init__()
        token = OTransformerConfig(d_model=WIDTH, nhead=4, dim_feedforward=2 * WIDTH, presence_mode="identity")
        unit = OTransformerConfig(d_model=ROW_WIDTH, nhead=8, dim_feedforward=2 * ROW_WIDTH, presence_mode="identity")
        self.row = OTransformerBlock(token, dtype=torch.float32)
        self.unit = OTransformerBlock(unit, dtype=torch.float32)
        self.collect = OTransformerBlock(token, dtype=torch.float32)
        self.write = OTransformerBlock(token, dtype=torch.float32)
        with torch.no_grad():
            for block in (self.row, self.unit, self.collect, self.write):
                block.attention.out_proj.weight.mul_(1 / sqrt(8 * rounds))
                block.ffn_out.weight.mul_(1 / sqrt(8 * rounds))
                block.attention.use_sdpa = True

    def _read_rows(self, tokens, units, row_mask):
        rows = self.row(torch.cat((tokens, units), dim=1), null_mask=~row_mask)
        tokens, units = rows.split((tokens.shape[1], SUBTOKENS), dim=1)
        return tokens.transpose(0, 1).contiguous(), units.flatten(1)

    def _receive(self, columns, joined, sources, slots, column_mask, allowed):
        units = self.unit(joined, sources, pair_allowed=allowed).unflatten(1, (SUBTOKENS, WIDTH))
        columns = self.write(columns, slots, null_mask=~column_mask)
        return columns.transpose(0, 1), units

    def forward(self, tokens, units, slots, column_mask, row_mask, n_context, allowed):
        columns, joined = self._read_rows(tokens, units, row_mask)
        sources = joined[:n_context]
        slots = self.collect(slots, columns[:, :n_context], source_eligible=column_mask[:, :n_context])
        tokens, units = self._receive(columns, joined, sources, slots, column_mask, allowed)
        return tokens, units, slots, sources

    def predict(self, tokens, units, sources, slots, column_mask, row_mask):
        columns, joined = self._read_rows(tokens, units, row_mask)
        return self._receive(columns, joined, sources, slots, column_mask, None)
