"""Versioned V11 quantile128 entry with gain-free classification Q/K RMSNorm."""

from dataclasses import asdict, dataclass
from math import sqrt

import torch
from torch.nn import functional as F

from .candidate.learned_origin import SharedLearnedOriginCodec
from .codec import CodecSettings
from .quantile_model import Prediction, V11 as LegacyV11, V11Settings as LegacySettings, WIDTH
from .quantile_readout import QuantileReferenceReadout
from .query_leverage import QueryShrinkage
from .ridge import fit_cell_ridge
from .wiring import HEAD_INITIAL_SEED, quantile_readout_hook


CHECKPOINT_FORMAT = "tabu.v11.classification-retrieval.v2"
LEGACY_FORMAT = "tabu.v11.axis-schedule.v1"
DOT = "dot"
QK_RMSNORM = "qk_rmsnorm"
DEFAULT_CLASSIFICATION_RETRIEVAL = QK_RMSNORM
# An epsilon of 1 in squared L2 units corresponds to 1/128 inside RMSNorm.
QK_RMS_EPSILON = 1.0 / WIDTH


@dataclass(frozen=True)
class V11Settings(LegacySettings):
    classification_retrieval: str = DEFAULT_CLASSIFICATION_RETRIEVAL

    def __post_init__(self):
        super().__post_init__()
        if self.classification_retrieval not in (DOT, QK_RMSNORM):
            raise ValueError(f"unknown classification retrieval: {self.classification_retrieval}")


class V11(LegacyV11):
    def classification_retrieval_config(self):
        mode = self.settings.classification_retrieval
        return {"mode":mode,"projected_width":WIDTH,"rms_epsilon":QK_RMS_EPSILON if mode==QK_RMSNORM else None,
                "rms_affine":False,"reference_softmax_temperature":1.0}

    def layout(self):
        return {**super().layout(),"classification_retrieval":self.classification_retrieval_config()}

    def _legacy_architecture(self):
        architecture = asdict(self.settings)
        architecture.pop("checkpoint_dynamics")
        architecture.pop("classification_retrieval")
        return architecture

    def get_extra_state(self):
        return {"format":CHECKPOINT_FORMAT,"architecture":self._legacy_architecture(),
                "classification_retrieval":self.classification_retrieval_config()}

    def legacy_extra_state(self):
        return {"format":LEGACY_FORMAT,"architecture":self._legacy_architecture()}

    def set_extra_state(self, state):
        if state == self.get_extra_state():
            return
        if self.settings.classification_retrieval == DOT and state == self.legacy_extra_state():
            return
        raise ValueError("V11 classification retrieval or axis settings do not match the checkpoint")

    def forward(self, table, y_fit, y_reference, target_column, *, ridge_generator=None):
        if target_column.kind == "numeric" or self.settings.classification_retrieval == DOT:
            return super().forward(table,y_fit,y_reference,target_column,ridge_generator=ridge_generator)
        if y_fit.shape != (table.fit_rows,):
            raise ValueError("fit labels must match exactly the S rows")
        if table.reference_rows:
            if y_reference is None or y_reference.shape != (table.reference_rows,):
                raise ValueError("reference labels must match exactly the R rows")
        elif y_reference is not None:
            raise ValueError("with R=S the fit labels already define the reference labels")

        with torch.autocast(device_type=self.initial_units.device.type,enabled=False):
            carriers = self.dynamics(table)
            target = self.codec.bind(target_column,y_fit)
            if target.bank.shape[0] < 2:
                raise ValueError("classification requires two or more legal target classes")
            fit_code = target.encode(y_fit)
            reference_code = fit_code if y_reference is None else target.encode(y_reference)
            ridge, used = fit_cell_ridge(carriers.readout[:table.fit_rows],fit_code,self.settings.ridge,
                                         self.settings.ridge_max_fit_rows,ridge_generator)
            base = ridge(carriers.readout[table.context_rows:])
            residuals = reference_code - ridge(carriers.readout[table.reference])
            q = self.retrieval_q(carriers.units[table.context_rows:].flatten(1))
            k = self.retrieval_k(carriers.units[table.reference].flatten(1))
            q = F.rms_norm(q,(WIDTH,),weight=None,eps=QK_RMS_EPSILON)
            k = F.rms_norm(k,(WIDTH,),weight=None,eps=QK_RMS_EPSILON)
            attention = ((q @ k.T) / sqrt(WIDTH)).softmax(dim=-1)
            return Prediction(target,carriers,ridge,base,residuals,attention,attention @ residuals,used)


def build_v11(settings, device, *, fused_column_read=True):
    model = V11(settings,SharedLearnedOriginCodec(settings.codec),fused_column_read=fused_column_read,
                defer_numeric_readout=True).to(device=device,dtype=torch.float32)
    QueryShrinkage(model,audit=False)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(HEAD_INITIAL_SEED)
        model.numeric_quantiles = QuantileReferenceReadout().to(model.initial_units)
    model.register_forward_hook(quantile_readout_hook)
    return model


def new_v11(ctx, device, *, classification_retrieval=DEFAULT_CLASSIFICATION_RETRIEVAL):
    """The normal from-scratch factory. The old identity provides shape only."""
    ctx["train"].seed_all(ctx["spec"]["seed"])
    old_identity = ctx["identity"]
    shape = old_identity["model"]["settings"]
    assert old_identity["precision"]=="fp32" and old_identity["tables_per_update"]==16
    settings = V11Settings(row_rounds=shape["row_rounds"],column_rounds=shape["column_rounds"],
                           ridge=shape["ridge"],feature_scale=shape["feature_scale"],codec=CodecSettings(**shape["codec"]),
                           checkpoint_dynamics=shape["checkpoint_dynamics"],ridge_max_fit_rows=shape["ridge_max_fit_rows"],
                           classification_retrieval=classification_retrieval)
    assert (settings.row_rounds,settings.column_rounds)==(6,6) and not settings.checkpoint_dynamics
    return build_v11(settings,device,fused_column_read=device=="cuda")


def load_legacy_for_paired_evaluation(model, state):
    """Opt in to the changed readout on a frozen v1 checkpoint during evaluation."""
    if model.settings.classification_retrieval != QK_RMSNORM or state["_extra_state"] != model.legacy_extra_state():
        raise ValueError("expected matching v1 weights and an explicit Q/K RMSNorm eval arm")
    return model.load_state_dict({**state,"_extra_state":model.get_extra_state()},strict=True)
