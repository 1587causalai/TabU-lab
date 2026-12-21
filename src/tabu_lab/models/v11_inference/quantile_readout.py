"""Numeric readout for the isolated V11 128-quantile training entry."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .reference_projection import project_coordinate

QUANTILES = 128
HEAD_WIDTH = 4
UNIT_WIDTH = 512


@dataclass(frozen=True)
class QuantilePrediction:
    offsets: Tensor
    center: float
    levels: Tensor

    @property
    def quantiles(self) -> Tensor:
        return self.offsets + self.center

    @property
    def prediction(self) -> Tensor:
        """Return the arithmetic mean of the decoded predictions in original units."""
        return self.quantiles.mean(dim=-1)

    def pinball(self, raw_targets: Tensor) -> Tensor:
        """Average pinball uniformly over the Query rows and all 128 levels."""
        if raw_targets.shape != self.offsets.shape[:1]:
            raise ValueError("pinball expects one raw target for each Query row")
        centered = (raw_targets.double() - self.center).to(self.offsets)
        error = centered.unsqueeze(-1) - self.offsets
        return torch.maximum(self.levels * error, (self.levels - 1) * error).mean()


class QuantileReferenceReadout(nn.Module):
    def __init__(self, *, per_quantile_keys: bool = True):
        super().__init__()
        self.query = nn.Linear(UNIT_WIDTH, QUANTILES * HEAD_WIDTH, bias=False, dtype=torch.float32)
        self.shared_key = nn.Linear(UNIT_WIDTH, HEAD_WIDTH, bias=False, dtype=torch.float32)
        nn.init.xavier_uniform_(self.query.weight)
        nn.init.xavier_uniform_(self.shared_key.weight)
        self.key_delta = (
            nn.Linear(UNIT_WIDTH, QUANTILES * HEAD_WIDTH, bias=False, dtype=torch.float32)
            if per_quantile_keys else None
        )
        if self.key_delta is not None:
            nn.init.zeros_(self.key_delta.weight)
        levels = (torch.arange(QUANTILES, dtype=torch.float32) + 0.5) / QUANTILES
        self.register_buffer("levels", levels, persistent=False)

    def forward(self, table, ridge_prediction, *, reference_legal: Tensor | None = None,
                reference_taper: Tensor | None = None, visible_bounds: tuple[Tensor, Tensor] | None = None
                ) -> QuantilePrediction:
        """Read a V11 numeric Prediction and its table's S/R/Q boundaries."""
        target = ridge_prediction.target
        if target.kind != "numeric":
            raise ValueError("the quantile readout expects a numeric target")
        units = ridge_prediction.carriers.units
        query_units = units[table.context_rows:].flatten(start_dim=1)
        reference_units = units[table.reference].flatten(start_dim=1)
        residuals = ridge_prediction.residuals
        if reference_legal is not None:
            if reference_legal.shape != reference_units.shape[:1] or reference_legal.dtype != torch.bool:
                raise ValueError("reference_legal must be a boolean mask over Reference rows")
            reference_legal = reference_legal.to(units.device)
            hidden = ~reference_legal[:, None]
            reference_units = reference_units.masked_fill(hidden, 0)
            residuals = residuals.masked_fill(hidden, 0)

        queries = self.query(query_units).unflatten(-1, (QUANTILES, HEAD_WIDTH))
        keys = self.shared_key(reference_units).unsqueeze(1)
        if self.key_delta is not None:
            keys = keys + self.key_delta(reference_units).unflatten(-1, (QUANTILES, HEAD_WIDTH))
        logits = torch.einsum("qhd,rhd->qhr", queries, keys) * (HEAD_WIDTH ** -0.5)
        if reference_legal is None:
            weights = logits.softmax(dim=-1)
        else:
            masked = logits.masked_fill(~reference_legal, -torch.inf)
            safe = torch.where(reference_legal.any(), masked, 0.0)
            weights = safe.softmax(dim=-1).masked_fill(~reference_legal, 0.0)

        # The numeric decoder projects linearly before sinh. Accumulating the
        # projected residual is equivalent to accumulating each 128-D residual.
        axis = target.direction
        residual_coordinates = (residuals @ axis) / axis.square().sum()
        if reference_taper is not None:
            # Taper drops Reference mass without renormalizing it.
            residual_coordinates = reference_taper * residual_coordinates
        z0 = target.coordinate(ridge_prediction.base).unsqueeze(-1)
        coordinates = z0 + weights @ residual_coordinates
        if visible_bounds is not None:
            coordinates, _, _ = project_coordinate(z0, coordinates, *visible_bounds)
        return QuantilePrediction(target.scale * coordinates.sinh(), target.center, self.levels)
