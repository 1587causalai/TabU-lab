"""V11 CPU tensor interface. All query targets stay outside Features."""
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor


@dataclass(frozen=True)
class Column:
    kind: Literal["numeric", "ordinal", "nominal"] = "numeric"
    domain: tuple[float, ...] | None = None
    nominal_rank_key: str | None = None


def check_source_rows(source_rows, n):
    if (not isinstance(source_rows, Tensor) or source_rows.device.type != "cpu"
            or source_rows.shape != (n,) or source_rows.dtype not in (torch.int32, torch.int64)):
        raise ValueError("source_rows must contain one CPU integer source row ID per original row")


@dataclass(frozen=True)
class Features:
    """Covariates on CPU in S, R, Q order. reference_rows=0 uses S as R."""

    values: Tensor
    observed: Tensor
    columns: tuple[Column, ...]
    fit_rows: int
    reference_rows: int
    allow_empty_query: bool = False
    source_rows: Tensor | None = None  # Table-local original row IDs in the same S, R, Q order.

    def __post_init__(self):
        if self.values.device.type != "cpu" or self.observed.device.type != "cpu":
            raise ValueError("raw values and visibility must be on CPU")
        if self.values.ndim != 2 or self.observed.shape != self.values.shape:
            raise ValueError("features and visibility must have matching [rows, columns] shapes")
        if self.source_rows is not None:
            check_source_rows(self.source_rows, len(self.values))
        if self.observed.dtype != torch.bool or len(self.columns) != self.values.shape[1]:
            raise ValueError("each feature needs a type and boolean visibility")
        if not self.columns or self.fit_rows < 2 or self.reference_rows < 0:
            raise ValueError("at least one feature and two fitted rows are required")
        if self.context_rows > len(self.values) or (self.context_rows == len(self.values) and not self.allow_empty_query):
            raise ValueError("at least one distinct Query row is required")

    @property
    def context_rows(self) -> int:
        return self.fit_rows + self.reference_rows

    @property
    def reference(self) -> slice:
        if self.reference_rows == 0:
            return slice(0, self.fit_rows)
        return slice(self.fit_rows, self.context_rows)
