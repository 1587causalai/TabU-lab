"""Differentiable joint forward and prediction-mode Context fit/query-only predict."""
from dataclasses import asdict, dataclass
from contextlib import nullcontext
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from .codebook import ValueMap
from .dual_stream import DualStream
from .encoding import KINDS, Categorical, Numeric, bind, tokens
from .round import ROW_WIDTH, SLOTS, SUBTOKENS, WIDTH, SymmetricRound
from .shared_ridge import SharedRidge, fit_shared_ridge
from .table import Column, Features, check_source_rows
from .typed_encoding import (AffineScale, AsinhNumericScale, CategoryCodes, LEGACY_SMOOTH,
                             SHARED_ASINH, SHARED_LINEAR, ThreeLineCodec, fp32_coordinate)


@dataclass(frozen=True)
class Settings:
    rounds: int = 6
    ridge: float = 0.01
    ridge_max_fit_rows: int = 10_000
    temperature: float = 1.0
    code_seed: int = 115
    value_map: str = "three_line"
    nominal_rank_seed: int = 115

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.rounds, self.ridge_max_fit_rows)):
            raise ValueError("rounds and ridge cap must be positive integers")
        if not all(math.isfinite(x) and x > 0 for x in (self.ridge, self.temperature)):
            raise ValueError("ridge and temperature must be finite and positive")
        if type(self.code_seed) is not int or not 0 <= self.code_seed < 2**64:
            raise ValueError("code seed must be a 64-bit unsigned integer")
        if type(self.nominal_rank_seed) is not int:
            raise ValueError("nominal rank seed must be an integer")
        if self.value_map not in ("three_line", "dual_stream", "raw"):
            raise ValueError("value_map must be three_line, dual_stream or raw")


@dataclass(frozen=True)
class Law:
    ridge: SharedRidge
    keys: Tensor
    residuals: Tensor
    candidates: Tensor | None
    target: Numeric | Categorical | AffineScale | CategoryCodes
    reference_source_rows: Tensor | None = None


@dataclass(frozen=True)
class Prediction:
    law: Law
    base: Tensor
    weights: Tensor
    embedding: Tensor
    logits: Tensor | None
    standardized: Tensor | None = None

    @property
    def probabilities(self):
        if self.logits is None:
            raise TypeError("continuous point prediction has no categorical probabilities")
        return self.logits.softmax(-1)

    @property
    def classes(self):
        return self.law.target.domain

    @property
    def mean(self):
        if isinstance(self.law.target, AffineScale):
            return self.law.target.restore(self.standardized)
        if not isinstance(self.law.target, Numeric):
            raise TypeError("numeric target required")
        return self.law.target.mean(self.probabilities)

    @property
    def cdf(self):
        if not isinstance(self.law.target, Numeric):
            raise TypeError("a binned numeric target is required for a CDF")
        return self.probabilities.cumsum(-1)

    def loss(self, query_truth):
        if query_truth.shape != (len(self.embedding),):
            raise ValueError("expected one truth per Query row")
        if isinstance(self.law.target, AffineScale):
            truth = fp32_coordinate(self.law.target.standardize(query_truth)).to(self.standardized)
            loss = F.mse_loss(self.standardized, truth)
            if isinstance(self.law.target, AsinhNumericScale) and not torch.isfinite(loss):
                raise ValueError("decoded standardized MSE exceeds the finite FP32 range")
            return loss
        ids = self.law.target.indices(query_truth)
        return F.cross_entropy(self.logits, ids.to(self.logits.device))


@dataclass(frozen=True)
class FitCache:
    rules: tuple
    stages: tuple
    law: Law
    model_signature: tuple


def _prediction_mask(rows, context, device):
    # Always prediction semantics, including when fit has zero ordinary Queries.
    allowed = torch.ones((rows, context), dtype=torch.bool, device=device)
    idx = torch.arange(context, device=device)
    allowed[context + idx, idx] = False
    return allowed


class AuxiliaryV115(nn.Module):
    @torch.inference_mode(False)
    def __init__(self, settings=Settings()):
        super().__init__()
        self.settings = settings
        self.codec = None
        typed = settings.value_map in ("three_line", "dual_stream")
        if not typed:
            self.mapping = ValueMap(settings.value_map)
        self.feature_seed = nn.Parameter(torch.empty(SUBTOKENS, WIDTH, dtype=torch.float32))
        self.unit_seed = nn.Parameter(torch.empty_like(self.feature_seed))
        self.slot_seed = nn.Parameter(torch.empty(SLOTS, WIDTH, dtype=torch.float32))
        seeds = [self.feature_seed, self.unit_seed, self.slot_seed]
        if not typed:
            self.directions = nn.Parameter(torch.empty(3, WIDTH, dtype=torch.float32))
            seeds.append(self.directions)
        for seed in seeds:
            nn.init.normal_(seed, std=1 / math.sqrt(WIDTH))
        self.stages = nn.ModuleList(SymmetricRound(settings.rounds) for _ in range(settings.rounds))
        self.unit_query = nn.Linear(ROW_WIDTH, ROW_WIDTH, bias=False, dtype=torch.float32)
        self.unit_key = nn.Linear(ROW_WIDTH, ROW_WIDTH, bias=False, dtype=torch.float32)
        nn.init.xavier_uniform_(self.unit_query.weight)
        nn.init.xavier_uniform_(self.unit_key.weight)
        if typed:
            # Initialize optional parameters last so a fixed seed gives both modes the same backbone.
            flow = DualStream() if settings.value_map == "dual_stream" else nn.Identity()
            self.codec = ThreeLineCodec(settings.code_seed, flow)

    def get_extra_state(self):
        state = {"architecture": "TabU V11.5", "settings": asdict(self.settings)}
        if self.codec is not None and self.codec.numeric_encoding is not None:
            state["numeric_covariates"] = self.codec.numeric_encoding
        return state

    def set_extra_state(self, state):
        saved = dict(state)
        scaling = saved.pop("numeric_covariates", None)
        if (saved != {"architecture": "TabU V11.5", "settings": asdict(self.settings)}
                or scaling not in (None, LEGACY_SMOOTH, SHARED_LINEAR, SHARED_ASINH) or (self.codec is None and scaling is not None)):
            raise ValueError("checkpoint settings differ; construct V11.5 with its saved settings")
        if self.codec is not None:
            # Unmarked three-line checkpoints were fitted with mean/std and a ±20 guard.
            self.codec.numeric_encoding = scaling

    def _input_cells(self, rules, values, observed):
        if (values.ndim != 2 or values.shape != observed.shape or values.shape[1] != len(rules)
                or values.device.type != "cpu" or observed.device.type != "cpu" or observed.dtype != torch.bool):
            raise ValueError("expected CPU [rows, fitted columns] values and boolean visibility")
        result = self.feature_seed.new_zeros(len(values), len(rules), WIDTH)
        mask = torch.zeros_like(observed)
        for j, rule in enumerate(rules):
            rows = torch.where(observed[:, j])[0]
            if not len(rows):
                continue
            visible = values[rows, j]
            if self.codec is None:
                encoded = tokens(rule, visible, self.mapping, self.settings.code_seed, self.directions)
            else:
                used, encoded = self.codec.inputs(rule, visible)
                rows = rows[used]
            result[rows.to(result.device), j] = encoded
            mask[rows, j] = True
        return result, mask.to(result.device)

    def _episode(self, table, y_fit, y_reference, target_column):
        c = table.context_rows
        if y_fit.shape != (table.fit_rows,) or y_fit.device.type != "cpu":
            raise ValueError("expected one CPU label per Fit original")
        if table.reference_rows:
            if (y_reference is None or y_reference.shape != (table.reference_rows,)
                    or y_reference.device.type != "cpu" or y_reference.dtype != y_fit.dtype):
                raise ValueError("expected matching CPU labels for independent Reference originals")
            y = torch.cat((y_fit, y_reference))
        else:
            if y_reference is not None:
                raise ValueError("pass None when Fit is also Reference")
            y = y_fit
        def fit_rule(column, visible, *, target=False):
            if self.codec is not None:
                return self.codec.bind(column, visible, target=target)
            return bind(column, visible, nominal_rank_seed=self.settings.nominal_rank_seed)

        rules = tuple(fit_rule(col, table.values[:c, j][table.observed[:c, j]])
                      for j, col in enumerate(table.columns))
        target = fit_rule(target_column, y, target=True)
        if self.codec is not None:
            bank, targets = self.codec.targets(target, y)
            labels = targets
        else:
            ids = target.indices(y)
            bank = self.mapping.encode_slots(range(target.size), self.settings.code_seed, self.directions.device)
            targets = bank[ids.to(bank.device)]
            _, ranks = target.inputs(y)
            labels = targets + ranks.to(bank)[:, None] * self.directions[KINDS.index(target.kind)]
        orig, visible = self._input_cells(rules, table.values[:c], table.observed[:c])
        query, query_visible = self._input_cells(rules, table.values[c:], table.observed[c:])
        # Encode Context independently of Query grouping, and duplicate it exactly once.
        cells = torch.cat((orig, orig, query))
        mask = torch.cat((visible, visible, query_visible))
        label_cell = torch.cat((labels, labels.new_zeros(len(cells) - c, WIDTH)))
        label_visible = torch.arange(len(cells), device=mask.device) < c
        return (torch.cat((cells, label_cell[:, None]), dim=1), torch.cat((mask, label_visible[:, None]), dim=1),
                rules, target, bank, targets)

    def _initialize(self, cells, mask):
        units = self.unit_seed.expand(len(cells), -1, -1)
        features = self.feature_seed.expand_as(units)
        hidden_visible = mask.new_ones((len(mask), SUBTOKENS))
        column_mask = torch.cat((mask, hidden_visible), dim=1).T
        row_mask = torch.cat((column_mask.T, hidden_visible), dim=1)
        return torch.cat((cells, features), dim=1), units, column_mask, row_mask

    def _joint(self, table, y_fit, y_reference, target_column, cache_stages):
        cells, mask, rules, target, bank, targets = self._episode(table, y_fit, y_reference, target_column)
        states, units, columns, rows = self._initialize(cells, mask)
        c = table.context_rows
        allowed = _prediction_mask(len(cells), c, cells.device)
        slots = self.slot_seed.expand(states.shape[1], -1, -1)
        layers = []
        for stage in self.stages:
            states, units, slots, sources = stage(states, units, slots, columns, rows, c, allowed)
            if cache_stages:
                layers.append((sources.clone(), slots))
        phi = states[:, -SUBTOKENS:].flatten(1)
        aux_phi = phi[c:2*c]
        fit = table.fit_rows
        ridge = fit_shared_ridge(aux_phi[:fit], targets[:fit], self.settings.ridge, self.settings.ridge_max_fit_rows)
        ref = slice(fit, c) if table.reference_rows else ridge.fit_indices
        residuals = targets[ref] - ridge(aux_phi[ref])
        keys = self.unit_key(units[c:2*c].flatten(1)[ref])
        reference_ids = None
        # Older archive loaders expose the same Features contract without row IDs.
        source_rows = getattr(table, "source_rows", None)
        if source_rows is not None:
            ref_rows = ref.cpu() if isinstance(ref, Tensor) else ref
            reference_ids = source_rows[:c][ref_rows].clone()
        law = Law(ridge, keys, residuals, bank, target, reference_ids)
        return law, phi[2*c:], units[2*c:].flatten(1), rules, tuple(layers)

    def _score_rows(self, law, phi, units, source_rows):
        references = law.reference_source_rows
        if (source_rows is None) != (references is None):
            raise ValueError("provide source_rows for both fitted Context and Query, or omit both for disjoint rows")
        if source_rows is not None:
            eligible = source_rows[:, None] != references[None, :]
            if not eligible.all():
                return self._readout(law, phi, units, eligible=eligible.to(units.device))
        return self._readout(law, phi, units)

    def _readout(self, law, phi, units, *, eligible=None):
        base = law.ridge(phi)
        scores = (self.unit_query(units) @ law.keys.T) / math.sqrt(ROW_WIDTH)
        if eligible is None:
            weights = scores.softmax(-1)
        else:
            empty = ~eligible.any(-1, keepdim=True)
            # Softmax needs finite input on an empty row. Its final mass there is zero.
            scores = scores.masked_fill(~eligible, -torch.inf).masked_fill(empty, 0.)
            weights = scores.softmax(-1).masked_fill(empty, 0.)
        # Projection distributes over this sum in the numeric embedding coordinate.
        # Keeping the vector here also serves categorical decoding and the optional inverse flow.
        embedding = base + weights @ law.residuals
        decoded = self.codec.inverse(embedding) if self.codec is not None else embedding
        if isinstance(law.target, AffineScale):
            coordinate = self.codec.coordinate(decoded)
            if isinstance(law.target, AsinhNumericScale):
                # Keep the public standardized output and MSE in (y-m)/s units.
                coordinate = fp32_coordinate(coordinate.sinh())
            return Prediction(law, base, weights, embedding, None, coordinate)
        # Expand -||x-y||^2 exactly algebraically, without allocating [Q,K,128].
        logits = 2 * (decoded @ law.candidates.T) - decoded.square().sum(-1, keepdim=True) - law.candidates.square().sum(-1)
        return Prediction(law, base, weights, embedding, logits / self.settings.temperature)

    def forward(self, table: Features, y_fit, y_reference, target_column: Column):
        if len(table.values) == table.context_rows:
            raise ValueError("forward expects ordinary Query rows; use fit for precomputation")
        # The forward transform and inverse must use the same spectral-normalized weights.
        cache_weights = parametrize.cached() if self.settings.value_map == "dual_stream" else nullcontext()
        with torch.autocast(device_type=self.feature_seed.device.type, enabled=False), cache_weights:
            law, phi, units, _, _ = self._joint(table, y_fit, y_reference, target_column, False)
            ids = table.source_rows[table.context_rows:] if law.reference_source_rows is not None else None
            return self._score_rows(law, phi, units, ids)

    def _signature(self):
        return (self.settings, self.codec.numeric_encoding if self.codec is not None else None,
                tuple((id(t), t._version, t.device, t.dtype)
                                     for t in (*self.parameters(), *self.buffers())))

    @torch.no_grad()
    def fit(self, table: Features, y_fit, y_reference, target_column: Column):
        if self.training or len(table.values) != table.context_rows:
            raise ValueError("fit expects eval mode and a Context-only table")
        with torch.autocast(device_type=self.feature_seed.device.type, enabled=False):
            law, _, _, rules, layers = self._joint(table, y_fit, y_reference, target_column, True)
        return FitCache(rules, layers, law, self._signature())

    @torch.no_grad()
    def predict(self, cache: FitCache, values: Tensor, observed: Tensor, *, source_rows: Tensor | None = None):
        if self.training or self._signature() != cache.model_signature:
            raise ValueError("predict needs the fitted eval model at the same weights, dtype and device")
        if not len(values):
            raise ValueError("predict expects a nonempty Query")
        if source_rows is not None:
            check_source_rows(source_rows, len(values))
        with torch.autocast(device_type=self.feature_seed.device.type, enabled=False):
            cells, mask = self._input_cells(cache.rules, values, observed)
            cells = torch.cat((cells, cells.new_zeros(len(cells), 1, WIDTH)), dim=1)
            mask = torch.cat((mask, mask.new_zeros(len(mask), 1)), dim=1)
            states, units, columns, rows = self._initialize(cells, mask)
            for stage, (sources, slots) in zip(self.stages, cache.stages, strict=True):
                states, units = stage.predict(states, units, sources, slots, columns, rows)
            return self._score_rows(cache.law, states[:, -SUBTOKENS:].flatten(1), units.flatten(1), source_rows)
