"""V11 axis induction, shared Cell ridge, and Unit residual retrieval."""

from dataclasses import asdict, dataclass, field
from math import isfinite, sqrt

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .codec import BoundCodec, CodecSettings, Column, ConstantWeightCodec, ValueCodec, WIDTH
from .otransformer import OTransformerBlock, OTransformerConfig
from .otransformer._module import deferred_finite_checks
from .ridge import Ridge, fit_cell_ridge


UNIT_SLOTS = 4
FEATURE_SLOTS = 128


@dataclass(frozen=True)
class V11Settings:
    row_rounds: int = 6
    column_rounds: int = 6
    ridge: float = 0.01
    feature_scale: float = 0.1
    checkpoint_dynamics: bool = False
    codec: CodecSettings = field(default_factory=CodecSettings)
    rows_per_stage: tuple[int, ...] = field(init=False)
    axis_order: tuple[str, ...] = field(init=False)

    ridge_max_fit_rows: int = 10_000
    ridge_solver: str = field(default="augmented_qr_implicit", init=False)

    def __post_init__(self):
        if type(self.row_rounds) is not int or type(self.column_rounds) is not int:
            raise ValueError("axis round counts must be integers")
        if not self.row_rounds >= self.column_rounds >= 1:
            raise ValueError("each column anchor needs at least one row round")
        if type(self.ridge_max_fit_rows) is not int or self.ridge_max_fit_rows < 1:
            raise ValueError("ridge_max_fit_rows must be a positive integer")
        if not isfinite(self.ridge) or self.ridge <= 0:
            raise ValueError("ridge strength must be finite and positive")
        if not isfinite(self.feature_scale):
            raise ValueError("feature scale must be finite")
        rows, surplus = divmod(self.row_rounds, self.column_rounds)
        per_stage = tuple(rows + int(stage < surplus) for stage in range(self.column_rounds))
        order = tuple(axis for count in per_stage for axis in ("row",) * count + ("column",))
        object.__setattr__(self, "rows_per_stage", per_stage)
        object.__setattr__(self, "axis_order", order)


@dataclass(frozen=True)
class Features:
    """Covariates on CPU in S, R, Q order. reference_rows=0 uses S as R."""

    values: Tensor
    observed: Tensor
    columns: tuple[Column, ...]
    fit_rows: int
    reference_rows: int

    def __post_init__(self):
        if self.values.device.type != "cpu" or self.observed.device.type != "cpu":
            raise ValueError("raw values and visibility must be on CPU")
        if self.values.ndim != 2 or self.observed.shape != self.values.shape:
            raise ValueError("features and visibility must have matching [rows, columns] shapes")
        if self.observed.dtype != torch.bool or len(self.columns) != self.values.shape[1]:
            raise ValueError("each feature needs a type and boolean visibility")
        if not self.columns or self.fit_rows < 2 or self.reference_rows < 0:
            raise ValueError("at least one feature and two fitted rows are required")
        if self.context_rows >= self.values.shape[0]:
            raise ValueError("at least one distinct Query row is required")

    @property
    def context_rows(self) -> int:
        return self.fit_rows + self.reference_rows

    @property
    def reference(self) -> slice:
        if self.reference_rows == 0:
            return slice(0, self.fit_rows)
        return slice(self.fit_rows, self.context_rows)


class InductionPair(nn.Module):
    def __init__(self, config: OTransformerConfig):
        super().__init__()
        self.row_collect = OTransformerBlock(config, dtype=torch.float32)
        self.row_read = OTransformerBlock(config, dtype=torch.float32)
        self.column_collect = OTransformerBlock(config, dtype=torch.float32)
        self.column_read = OTransformerBlock(config, dtype=torch.float32)

    def forward(self, cells, units, features, observed, context_rows):
        units = self.row_collect(units, cells, source_eligible=observed)
        cells = self.row_read(cells, units, null_mask=~observed)
        cells_columns = cells.transpose(0, 1)
        features = self.column_collect(
            features, cells_columns[:, :context_rows],
            source_eligible=observed[:context_rows].T,
        )
        cells_columns = self.column_read(cells_columns, features, null_mask=~observed.T)
        return cells_columns.transpose(0, 1), units, features


@dataclass(frozen=True)
class Carriers:
    cells: Tensor
    units: Tensor
    features: Tensor
    readout: Tensor


@dataclass(frozen=True)
class Prediction:
    target: BoundCodec
    carriers: Carriers
    ridge: Ridge
    base: Tensor
    residuals: Tensor
    attention: Tensor | None
    correction: Tensor | None
    ridge_fit_rows: int

    @property
    def code(self) -> Tensor:
        if self.correction is None:
            raise RuntimeError("numeric readout has not been applied")
        return self.base + self.correction

    def arms(self) -> dict[str, Tensor]:
        if self.base.shape[0] < 2:
            raise ValueError("the shuffled correction needs at least two Query rows")
        return {
            "no_correction": self.base,
            "uniform_offset": self.base + self.residuals.mean(dim=0),
            "matched_unit": self.code,
            "shuffled_unit": self.base + self.correction.roll(1, dims=0),
        }


class RowRound(nn.Module):
    """Collect from the same row's cells and read back only its Unit slots."""

    def __init__(self, config):
        super().__init__()
        self.collect = OTransformerBlock(config, dtype=torch.float32)
        self.read = OTransformerBlock(config, dtype=torch.float32)

    def forward(self, cells, units, observed):
        units = self.collect(units, cells, source_eligible=observed)
        cells = self.read(cells, units, null_mask=~observed)
        return cells, units


class V11(nn.Module):
    def __init__(self, settings: V11Settings, codec: nn.Module | None = None, *,
                 fused_column_read: bool = False, defer_numeric_readout: bool = False):
        super().__init__()
        self.settings = settings
        self.defer_numeric_readout = defer_numeric_readout
        self.codec: ValueCodec = ConstantWeightCodec(settings.codec) if codec is None else codec
        config = OTransformerConfig(d_model=WIDTH, nhead=4, dim_feedforward=256)
        self.pairs = nn.ModuleList(InductionPair(config) for _ in range(settings.column_rounds))
        self.initial_units = nn.Parameter(torch.empty(UNIT_SLOTS, WIDTH, dtype=torch.float32))
        self.initial_features = nn.Parameter(torch.empty(FEATURE_SLOTS, WIDTH, dtype=torch.float32))
        nn.init.normal_(self.initial_units, std=1 / sqrt(WIDTH))
        nn.init.normal_(self.initial_features, std=1 / sqrt(WIDTH))
        self.retrieval_q = nn.Linear(UNIT_SLOTS * WIDTH, WIDTH, bias=False, dtype=torch.float32)
        self.retrieval_k = nn.Linear(UNIT_SLOTS * WIDTH, WIDTH, bias=False, dtype=torch.float32)
        nn.init.xavier_uniform_(self.retrieval_q.weight)
        nn.init.xavier_uniform_(self.retrieval_k.weight)
        self.extra_rows = nn.ModuleList(
            nn.ModuleList(RowRound(config) for _ in range(count - 1))
            for count in settings.rows_per_stage
        )
        self.fused_column_read = fused_column_read
        for pair in self.pairs:
            pair.column_read.attention.fuse_score_preparation = fused_column_read

    def encode_features(self, table: Features) -> tuple[Tensor, Tensor]:
        observed = table.observed.to(self.initial_units.device)
        encoded = []
        for j, column in enumerate(table.columns):
            raw = table.values[:, j]
            visible = table.observed[:, j]
            support = raw[:table.fit_rows][visible[:table.fit_rows]]
            codec = self.codec.bind(column, support)
            code = self.initial_units.new_zeros((len(raw), WIDTH))
            code[observed[:, j]] = codec.encode(raw[visible], allow_unknown=True)
            encoded.append(code)
        return torch.stack(encoded, dim=1), observed

    def dynamics(self, table: Features) -> Carriers:
        cells, observed = self.encode_features(table)
        rows, columns, _ = cells.shape
        units = self.initial_units.expand(rows, -1, -1)
        features = self.initial_features.expand(columns, -1, -1)
        recompute = self.settings.checkpoint_dynamics and torch.is_grad_enabled()
        with deferred_finite_checks():
            for extra, anchor in zip(self.extra_rows, self.pairs, strict=True):
                # Each stage ends in the original immediate row -> column pair.
                # Any additional row rounds run before that pair.
                for row in extra:
                    if recompute:
                        cells, units = checkpoint(row, cells, units, observed, use_reentrant=False)
                    else:
                        cells, units = row(cells, units, observed)
                inputs = (cells, units, features, observed, table.context_rows)
                if recompute:
                    cells, units, features = checkpoint(anchor, *inputs, use_reentrant=False)
                else:
                    cells, units, features = anchor(*inputs)

        readout = cells
        if self.settings.feature_scale != 0:
            delta = features * (self.settings.feature_scale / sqrt(WIDTH))
            readout = cells + torch.bmm(cells.transpose(0, 1), delta).transpose(0, 1)
        return Carriers(cells, units, features, readout)

    def layout(self) -> dict:
        return {
            "settings": asdict(self.settings),
            "column_read_kernel": "fused_scores" if self.fused_column_read else "torch",
            "otransformer_blocks": sum(isinstance(module, OTransformerBlock) for module in self.modules()),
            "parameters": sum(parameter.numel() for parameter in self.parameters()),
            "carrier_shapes": {
                "cell": ["rows", "columns", WIDTH],
                "unit": ["rows", UNIT_SLOTS, WIDTH],
                "feature": ["columns", FEATURE_SLOTS, WIDTH],
                "ridge_slopes": ["columns", WIDTH],
                "ridge_intercept": [WIDTH],
                "query_and_key_weights": [WIDTH, UNIT_SLOTS * WIDTH],
            },
        }

    def get_extra_state(self) -> dict:
        architecture = asdict(self.settings)
        architecture.pop("checkpoint_dynamics")
        return {"format": "tabu.v11.axis-schedule.v1", "architecture": architecture}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("V11 axis schedule or model settings do not match this checkpoint")

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        self.set_extra_state(state_dict.get(prefix + "_extra_state"))
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(
        self, table: Features, y_fit: Tensor, y_reference: Tensor | None, target_column: Column,
        *, ridge_generator: torch.Generator | None = None,
    ) -> Prediction:
        if y_fit.shape != (table.fit_rows,):
            raise ValueError("fit labels must match exactly the S rows")
        if table.reference_rows:
            if y_reference is None or y_reference.shape != (table.reference_rows,):
                raise ValueError("reference labels must match exactly the R rows")
        elif y_reference is not None:
            raise ValueError("with R=S the fit labels already define the reference labels")

        with torch.autocast(device_type=self.initial_units.device.type, enabled=False):
            carriers = self.dynamics(table)
            target = self.codec.bind(target_column, y_fit)
            if target_column.kind != "numeric" and target.bank.shape[0] < 2:
                raise ValueError("classification requires two or more legal target classes")
            fit_code = target.encode(y_fit)
            reference_code = fit_code if y_reference is None else target.encode(y_reference)
            ridge, used = fit_cell_ridge(
                carriers.readout[:table.fit_rows], fit_code, self.settings.ridge,
                self.settings.ridge_max_fit_rows, ridge_generator,
            )
            base = ridge(carriers.readout[table.context_rows:])
            residuals = reference_code - ridge(carriers.readout[table.reference])
            if self.defer_numeric_readout and target_column.kind == "numeric":
                return Prediction(target, carriers, ridge, base, residuals, None, None, used)
            q = self.retrieval_q(carriers.units[table.context_rows:].flatten(start_dim=1))
            k = self.retrieval_k(carriers.units[table.reference].flatten(start_dim=1))
            attention = ((q @ k.T) / sqrt(WIDTH)).softmax(dim=-1)
            return Prediction(target, carriers, ridge, base, residuals, attention, attention @ residuals, used)
