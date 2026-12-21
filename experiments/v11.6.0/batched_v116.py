"""Batch independent V11.6 tables through the existing rounds; keep each solver local."""

from dataclasses import replace

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from preparations.tabu_v115.model import _prediction_mask
from preparations.tabu_v115.round import SUBTOKENS, WIDTH
from preparations.tabu_v116 import AuxiliaryV116, Column, Features
from preparations.tabu_v116.layout import canonical_layout


def episode_inputs(task, x, support):
    columns = tuple(Column(nominal_rank_key=f"x{i:04}") for i in range(x.shape[1]))
    table = Features(x, x.isfinite(), columns, len(support), 0, source_rows=torch.arange(len(x)))
    if task == "classification":
        classes = tuple(support.unique().tolist())
        if len(classes) < 2:
            raise ValueError("classification needs two or more Support classes")
        target = Column("nominal", classes)
    else:
        target = Column("numeric")
    return table, support, None, target


def batched_round(stage, tokens, units, slots, column_mask, row_mask, allowed):
    context_rows = allowed.shape[-1]
    read = stage.row(torch.cat((tokens, units), dim=-2), null_mask=~row_mask)
    tokens, joined = read.split((tokens.shape[-2], SUBTOKENS), dim=-2)
    columns = tokens.transpose(1, 2).contiguous()
    joined = joined.flatten(-2)
    sources = joined[:, :context_rows]
    slots = stage.collect(slots, columns[:, :, :context_rows], source_eligible=column_mask[:, :, :context_rows])
    units = stage.unit(joined, sources, pair_allowed=allowed).unflatten(-1, (SUBTOKENS, WIDTH))
    columns = stage.write(columns, slots, null_mask=~column_mask)
    return columns.transpose(1, 2), units, slots


class BatchedV116(AuxiliaryV116):
    def forward_batch(self, items, *, recompute=False):
        if not items:
            raise ValueError("forward_batch needs at least one table")
        geometry = {(len(table.values), table.context_rows) for table, *_ in items}
        if len(geometry) != 1:
            raise ValueError("tables in one V11.6 microbatch must have identical row and Context counts")
        rows, context_rows = geometry.pop()
        if rows <= context_rows or self.feature_seed.dtype != torch.float32:
            raise ValueError("forward_batch expects ordinary Query rows and FP32 parameters")
        canonical = [(*canonical_layout(table, y_fit, y_reference)[:4], target)
                     for table, y_fit, y_reference, target in items]
        with torch.autocast(device_type=self.feature_seed.device.type, enabled=False):
            episodes = [self._episode(table, fit, ref, target) for table, fit, ref, _, target in canonical]
            batch_size = len(episodes)
            num_rows = episodes[0][0].shape[0]
            num_cols = max(cells.shape[1] for cells, *_ in episodes)
            states = torch.stack([F.pad(cells, (0, 0, 0, num_cols-cells.shape[1]))
                                  for cells, *_ in episodes])
            mask = torch.stack([F.pad(visible, (0, num_cols-visible.shape[1]), value=False)
                                for _, visible, *_ in episodes])
            units = self.unit_seed.expand(batch_size, num_rows, -1, -1)
            features = self.feature_seed.expand_as(units)
            hidden_visible = mask.new_ones((batch_size, num_rows, SUBTOKENS))
            column_mask = torch.cat((mask, hidden_visible), dim=-1).transpose(1, 2)
            row_mask = torch.cat((column_mask.transpose(1, 2), hidden_visible), dim=-1)
            states = torch.cat((states, features), dim=-2)
            slots = self.slot_seed.expand(batch_size, states.shape[2], -1, -1)
            allowed = _prediction_mask(num_rows, context_rows, states.device).expand(batch_size, -1, -1)
            for stage in self.stages:
                if recompute and torch.is_grad_enabled():
                    states, units, slots = checkpoint(
                        batched_round, stage, states, units, slots, column_mask, row_mask, allowed,
                        use_reentrant=False, preserve_rng_state=False,
                    )
                else:
                    states, units, slots = batched_round(stage, states, units, slots, column_mask, row_mask, allowed)

            predictions = []
            for i, ((table, fit, ref, order, _), (_, _, rules, target, bank, targets)) in enumerate(
                    zip(canonical, episodes, strict=True)):
                law, phi, query_units, _, _ = self._finish_joint(
                    table, fit, ref, states[i], units[i], rules, target, bank, targets, ()
                )
                ids = table.source_rows[context_rows:] if law.reference_source_rows is not None else None
                prediction = self._score_rows(law, phi, query_units, ids)
                predictions.append(replace(prediction, law=replace(law, reference_indices=order[law.reference_indices])))
        return predictions
