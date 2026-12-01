"""CPU reference implementation of the V11.6 three-line backbone and Algorithm A."""

from dataclasses import asdict, dataclass, replace
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from preparations.tabu_v115.model import (
    AuxiliaryV115,
    FitCache,
    Settings as BackboneSettings,
    _prediction_mask,
)
from preparations.tabu_v115.round import SUBTOKENS
from preparations.tabu_v115.typed_encoding import AffineScale, SHARED_LINEAR, fp32_coordinate
from .layout import canonical_layout
from .solver import LocalCache, fit_local, local_readout


@dataclass(frozen=True)
class Settings(BackboneSettings):
    rank: int = 32
    slope_penalty: float = 0.03
    intercept_penalty: float = 0.01
    local_strength: float = 16.0
    prior_dim_scale: float = 1.0
    attention_metric: str = "rms_mean_dot"
    sd_range_floor: float = 1e-6

    def __post_init__(self):
        super().__post_init__()
        if self.value_map != "three_line" or self.ridge_max_fit_rows < 2:
            raise ValueError("Algorithm A requires three-line encoding and at least two fitted rows")
        if type(self.rank) is not int or not 1 <= self.rank <= 512:
            raise ValueError("rank must be between 1 and 512")
        if not all(
            math.isfinite(x) and x > 0
            for x in (self.slope_penalty, self.intercept_penalty, self.local_strength)
        ):
            raise ValueError("local strengths must be positive and finite")
        if not (math.isfinite(self.prior_dim_scale) and self.prior_dim_scale >= 0):
            raise ValueError("prior_dim_scale must be finite and nonnegative")
        if not 0 <= self.sd_range_floor <= 1:
            raise ValueError("invalid SD floor")
        if self.attention_metric not in ("rms_dot", "rms_mean_dot"):
            raise ValueError("unknown attention metric")


def rms_normalize(x):
    return x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()


def allocation(q, keys, temperature, beta, eligible, metric):
    scores = q @ keys.T
    if metric == "rms_mean_dot":
        # Each RMS-normalized vector has norm at most sqrt(d).
        scores = scores / q.shape[1]
    scores = scores * temperature
    if eligible is None:
        log_count = scores.new_full((len(scores), 1), math.log(len(keys)))
    else:
        scores = scores.masked_fill(~eligible, -torch.inf)
        log_count = eligible.sum(-1, keepdim=True).clamp_min(1).to(scores).log()
    mass = torch.cat((scores, log_count + 3 * beta.tanh()), dim=1).softmax(-1)
    return mass[:, :-1], mass[:, -1]


@dataclass(frozen=True)
class Law:
    local: LocalCache
    keys: Tensor
    target: object
    candidates: Tensor | None
    sd_in_codec_units: Tensor | None
    reference_source_rows: Tensor | None
    reference_indices: Tensor


@dataclass(frozen=True)
class ContextCache(FitCache):
    column_order: tuple


@dataclass(frozen=True)
class Prediction:
    law: Law
    base: Tensor
    output: Tensor
    weights: Tensor
    sink_mass: Tensor
    coefficients: Tensor
    logits: Tensor | None

    @property
    def standardized(self):
        if self.logits is not None:
            raise TypeError("standardized coordinates require a numeric target")
        return self.output[:, 0]

    @property
    def mean(self):
        return self.law.target.restore(self.standardized)

    @property
    def classes(self):
        return self.law.target.domain

    @property
    def probabilities(self):
        if self.logits is None:
            raise TypeError("class probabilities require a categorical target")
        return self.logits.softmax(-1)

    def loss(self, truth):
        if truth.shape != (len(self.output),):
            raise ValueError("expected one truth per Query row")
        if self.logits is not None:
            return F.cross_entropy(self.logits, self.law.target.indices(truth).to(self.logits.device))
        # Standardize truth in anchored CPU FP64, then compute Huber on-device without a GPU->CPU sync.
        truth_z = fp32_coordinate(self.law.target.standardize(truth)).to(self.standardized)
        sd = self.law.sd_in_codec_units.to(self.standardized)
        error = (self.standardized - truth_z) / sd
        loss = F.huber_loss(error, torch.zeros_like(error), delta=5.0, reduction="none")
        result = (loss / len(loss)).sum()
        if not result.isfinite():
            raise FloatingPointError("Context-SD Huber loss exceeded the FP32 range")
        return result


class AuxiliaryV116(AuxiliaryV115):
    @torch.inference_mode(False)
    def __init__(self, settings=Settings()):
        super().__init__(settings)
        self.codec.numeric_encoding = SHARED_LINEAR  # V11.6 section 2 defines z(v) directly.
        self.temperature_raw = nn.Parameter(torch.tensor(math.log(math.expm1(8.0)), dtype=torch.float32))
        self.sink_bias_raw = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def get_extra_state(self):
        return {
            "architecture": "TabU V11.6 A",
            "local_target": "shared_prior_residual",
            "sink_prior": "diagonal_mass",
            "settings": asdict(self.settings),
        }

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError(
                "checkpoint is not a matching V11.6 Algorithm A configuration with ordinary residuals"
            )

    def forward(self, table, y_fit, y_reference, target_column):
        table, fit_y, ref_y, order, _ = canonical_layout(table, y_fit, y_reference)
        pred = super().forward(table, fit_y, ref_y, target_column)
        return replace(pred, law=replace(pred.law, reference_indices=order[pred.law.reference_indices]))

    def fit(self, table, y_fit, y_reference, target_column):
        table, fit_y, ref_y, order, columns = canonical_layout(table, y_fit, y_reference)
        cache = super().fit(table, fit_y, ref_y, target_column)
        law = replace(cache.law, reference_indices=order[cache.law.reference_indices])
        return ContextCache(cache.rules, cache.stages, law, cache.model_signature, columns)

    def predict(self, cache, values, observed, *, source_rows=None):
        if values.ndim != 2 or values.shape != observed.shape or values.shape[1] != len(cache.rules):
            raise ValueError("expected Query values and masks in the original fitted column order")
        return super().predict(
            cache, values[:, cache.column_order], observed[:, cache.column_order], source_rows=source_rows
        )

    def _joint(self, table, y_fit, y_reference, target_column, cache_stages):
        if self.feature_seed.dtype != torch.float32:
            raise ValueError("V11.6 requires FP32 parameters")
        cells, mask, rules, target, bank, targets = self._episode(
            table, y_fit, y_reference, target_column
        )
        states, units, columns, rows = self._initialize(cells, mask)
        c, n = table.context_rows, table.fit_rows
        allowed = _prediction_mask(len(cells), c, cells.device)
        slots = self.slot_seed.expand(states.shape[1], -1, -1)
        layers = []
        for stage in self.stages:
            states, units, slots, sources = stage(states, units, slots, columns, rows, c, allowed)
            if cache_stages:
                layers.append((sources.clone(), slots))
        return self._finish_joint(table, y_fit, y_reference, states, units, rules, target, bank, targets, layers)

    def _finish_joint(self, table, y_fit, y_reference, states, units, rules, target, bank, targets, layers):
        c, n = table.context_rows, table.fit_rows
        phi = states[:, -SUBTOKENS:].flatten(1)
        aux = phi[c : 2 * c]
        sd = None
        if isinstance(target, AffineScale):
            visible = torch.cat((y_fit, y_reference)) if y_reference is not None else y_fit
            z = target.standardize(visible)
            targets = fp32_coordinate(z)[:, None].to(aux.device)
            sd = (
                z.new_ones(())
                if target.constant
                else torch.maximum(
                    z.std(correction=0), (z.max() - z.min()) * self.settings.sd_range_floor
                )
            )
        independent = table.reference_rows > 0
        local = fit_local(
            aux[:n],
            targets[:n],
            aux[n:] if independent else None,
            targets[n:] if independent else None,
            self.settings,
        )
        ref = slice(n, c) if independent else local.prior.fit_indices
        ref_cpu = ref.cpu() if isinstance(ref, Tensor) else ref
        keys = rms_normalize(self.unit_key(units[c : 2 * c].flatten(1)[ref]))
        ids = getattr(table, "source_rows", None)
        law = Law(
            local,
            keys,
            target,
            bank,
            sd,
            ids[:c][ref_cpu].clone() if ids is not None else None,
            torch.arange(c)[ref_cpu],
        )
        return law, phi[2 * c :], units[2 * c :].flatten(1), rules, tuple(layers)

    def _readout(self, law, phi, units, *, eligible=None):
        q = rms_normalize(self.unit_query(units))
        weights, sink = allocation(
            q,
            law.keys,
            F.softplus(self.temperature_raw),
            self.sink_bias_raw,
            eligible,
            self.settings.attention_metric,
        )
        base, output, coefficients = local_readout(
            law.local,
            phi,
            self.settings.local_strength * weights,
            self.settings.intercept_penalty,
            self.settings.slope_penalty,
            sink_weight=self.settings.local_strength * sink,
        )
        logits = None
        if law.candidates is not None:
            bank = law.candidates
            # Omit -||output||^2: constant across classes for softmax and prone to FP32 cancellation.
            logits = (2 * output @ bank.T - bank.square().sum(-1)) / self.settings.temperature
        return Prediction(law, base, output, weights, sink, coefficients, logits)
