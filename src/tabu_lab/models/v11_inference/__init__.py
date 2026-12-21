"""Frozen pure-inference runtime for TabU V11 base 909.

Note: `tabu_lab.models.v11_inference.otransformer` is the frozen P02 snapshot
required to reproduce V11 base 909 weights bit-identically; general composable
operators (`OAttention`, `OMAB`, `OLinearAttention`, `ONorm`) live in
`tabu_lab.primitives`.
"""

from .codec import CodecSettings, Column
from .quantile_model import Features
from .v11_qk_v2 import V11, V11Settings, build_v11

__all__ = [
    "CodecSettings",
    "Column",
    "Features",
    "V11",
    "V11Settings",
    "build_v11",
]
