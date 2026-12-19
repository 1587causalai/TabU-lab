"""Reference operator primitives for TabU-family models.

Boundary note:
`tabu_lab.primitives` exports general composable operators (`OAttention`, `OMAB`,
`OLinearAttention`, `ONorm`, coupling, and local routing readouts). The frozen
`tabu_lab.models.v11_inference.otransformer` submodule is an isolated historical
P02 snapshot preserved solely for bit-exact V11 base 909 inference reproduction.
"""

from .coupling import AffineCoupling, CouplingValueMap, inverse_perturbation_gain
from .mab import MAB, MABAttention, MABOutput
from .oattention import OAttention, OAttentionOutput, o_inject, presence_gate
from .olinear_attention import OLinearAttention, ONorm
from .omab import OMAB, OMABOutput
from .routing import (
    CategoricalReadoutOutput,
    NumericReadoutOutput,
    RoutingOutput,
    SameColumnNumericLocalLinear,
    SameColumnNumericNW,
    categorical_from_routing,
    masked_rbf_weights,
)

__all__ = [
    "MAB",
    "OMAB",
    "AffineCoupling",
    "CategoricalReadoutOutput",
    "CouplingValueMap",
    "MABAttention",
    "MABOutput",
    "NumericReadoutOutput",
    "OAttention",
    "OAttentionOutput",
    "OLinearAttention",
    "OMABOutput",
    "ONorm",
    "RoutingOutput",
    "SameColumnNumericLocalLinear",
    "SameColumnNumericNW",
    "categorical_from_routing",
    "inverse_perturbation_gain",
    "masked_rbf_weights",
    "o_inject",
    "presence_gate",
]
