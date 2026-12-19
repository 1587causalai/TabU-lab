"""Connect the quantile readout to the native V11 fitting and classification paths."""

from dataclasses import dataclass, replace

import torch
from torch import Tensor

from .candidate.learned_origin import SharedLearnedOriginCodec
from .query_leverage import QueryShrinkage
from .reference_projection import ReferenceProjection


from .quantile_model import Prediction, V11
from .quantile_readout import HEAD_WIDTH, QUANTILES, UNIT_WIDTH, QuantilePrediction, QuantileReferenceReadout


BANDWIDTH_FLOOR = 1e-3
MAD_SIGMA = 1.4826


class ReferenceGate:
    """Post-softmax attenuation on the numeric path, with zero mass replacement."""

    def __init__(self, capture: bool = False) -> None:
        self.capture = capture
        self.last = None

    def __call__(self, _module, args, prediction):
        table, ys, yr, target_column = args
        if target_column.kind != "numeric":
            return None
        target = prediction.target
        labels_r = ys if yr is None else yr
        z_s = target.coordinate(target.encode(ys))
        z_r = target.coordinate(target.encode(labels_r))
        reference = table.reference
        z_fit = target.coordinate(prediction.ridge(prediction.carriers.readout[reference]))
        low = torch.minimum(z_s.min(), z_r.min())
        high = torch.maximum(z_s.max(), z_r.max())
        median = z_r.quantile(0.5)
        width = (MAD_SIGMA * (z_r - median).abs().quantile(0.5)).clamp_min(BANDWIDTH_FLOOR)
        d = torch.maximum(low - z_fit, z_fit - high).clamp_min(0.0)
        factors = (1.0 - d / width).clamp_min(0.0)
        weights = prediction.attention * factors
        return replace(prediction, correction=weights @ prediction.residuals)


DEFAULT_READOUT = "quantile128"
MEDIAN_READOUT = "median"
HEAD_PREFIX = "numeric_quantiles."
HEAD_INITIAL_SEED = 260128
READOUT_SPEC = {
    "mode": DEFAULT_READOUT, "lanes": QUANTILES, "head_width": HEAD_WIDTH, "unit_width": UNIT_WIDTH,
    "init_seed": HEAD_INITIAL_SEED, "new_query_and_shared_key": "xavier_uniform",
    "key_delta": "zeros", "objective": "mean_raw_quantile_pinball", "default_prediction": "decoded_lane_mean",
}


@dataclass(frozen=True)
class QuantileEpisode:
    target: object
    ridge: object
    ridge_fit_rows: int
    output: QuantilePrediction
    visible_raw_range: tuple[float, float]

    @property
    def quantiles(self) -> Tensor:
        return self.output.quantiles

    @property
    def prediction(self) -> Tensor:
        return self.output.prediction

    @property
    def code(self) -> Tensor:
        """Encode the default raw mean for callers expecting a single value code."""
        z_mean = torch.asinh(self.output.offsets.mean(-1) / self.target.scale)
        return self.target.base + z_mean.unsqueeze(-1) * self.target.direction


def quantile_readout_hook(model, args, prediction: Prediction):
    table, ys, yr, column = args
    if column.kind != "numeric":
        return None
    if yr is None:
        yr = ys
    target = prediction.target
    zs, zr = (target.coordinate(target.encode(y)) for y in (ys, yr))
    bounds = (torch.minimum(zs.min(), zr.min()), torch.maximum(zs.max(), zr.max()))
    zr_fitted = target.coordinate(prediction.ridge(prediction.carriers.readout[table.reference]))
    width = (MAD_SIGMA * (zr - zr.quantile(.5)).abs().quantile(.5)).clamp_min(BANDWIDTH_FLOOR)
    distance = torch.maximum(bounds[0] - zr_fitted, zr_fitted - bounds[1]).clamp_min(0.)
    taper = (1. - distance / width).clamp_min(0.)
    output = model.numeric_quantiles(table, prediction, reference_taper=taper, visible_bounds=bounds)
    raw_bounds = (min(float(ys.min()), float(yr.min())), max(float(ys.max()), float(yr.max())))
    return QuantileEpisode(target, prediction.ridge, prediction.ridge_fit_rows, output, raw_bounds)


def build_model(settings, device, *, readout=DEFAULT_READOUT, fused_column_read=True):
    if readout not in (DEFAULT_READOUT, MEDIAN_READOUT):
        raise ValueError(f"unknown regression readout {readout!r}")
    quantiles = readout == DEFAULT_READOUT
    model = V11(settings, SharedLearnedOriginCodec(settings.codec), fused_column_read=fused_column_read,
                defer_numeric_readout=quantiles).to(device=device, dtype=torch.float32)
    QueryShrinkage(model, audit=False)
    if quantiles:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(HEAD_INITIAL_SEED)
            model.numeric_quantiles = QuantileReferenceReadout().to(model.initial_units)
        model.register_forward_hook(quantile_readout_hook)
    else:
        model.register_forward_hook(ReferenceGate())
        model.register_forward_hook(ReferenceProjection())
    return model
