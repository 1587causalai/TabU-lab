"""Batched augmented ridge QR with a first-order implicit backward."""

from dataclasses import dataclass
from math import isfinite, sqrt

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable


@dataclass(frozen=True)
class Ridge:
    slopes: Tensor
    intercept: Tensor

    def __call__(self, x: Tensor) -> Tensor:
        return (x * self.slopes).sum(dim=1) + self.intercept


# Bound a single augmented design allocation when S or the feature width grows.
# The reduced Q and any workspace are additional. The S1 shapes fit in one batch.
MAX_DESIGN_BYTES = 64 * 1024 * 1024


def _qr_chunk(x, y, scale, penalty):
    systems, _, columns = x.shape
    design = torch.cat((x / scale, penalty.expand(systems, -1, -1)), dim=-2)
    target = torch.cat((y / scale, y.new_zeros(systems, columns, 1)), dim=-2)
    q, r = torch.linalg.qr(design, mode="reduced")
    return torch.linalg.solve_triangular(r, q.mT @ target, upper=True), r


class _CenteredQRSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, strength):
        systems, rows, columns = x.shape
        scale = sqrt(rows)
        penalty = sqrt(strength) * torch.eye(columns, dtype=x.dtype, device=x.device)
        bytes_per_system = (rows + columns) * columns * x.element_size()
        per_chunk = max(1, MAX_DESIGN_BYTES // bytes_per_system)
        if systems <= per_chunk:
            slopes, factors = _qr_chunk(x, y, scale, penalty)
        else:
            pieces = [_qr_chunk(x_part, y_part, scale, penalty)
                      for x_part, y_part in zip(x.split(per_chunk), y.split(per_chunk), strict=True)]
            slopes = torch.cat([piece[0] for piece in pieces])
            factors = torch.cat([piece[1] for piece in pieces])
        ctx.save_for_backward(x, y, factors, slopes)
        return slopes

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_slopes):
        x, y, r, slopes = ctx.saved_tensors
        # Adjoint solve with the same triangular factor. No Gram is formed.
        intermediate = torch.linalg.solve_triangular(r.mT, grad_slopes, upper=False)
        adjoint = torch.linalg.solve_triangular(r, intermediate, upper=True)
        projected_adjoint = x @ adjoint
        rows = x.size(-2)
        grad_x = None
        if ctx.needs_input_grad[0]:
            residual = y - x @ slopes
            grad_x = (residual @ adjoint.mT - projected_adjoint @ slopes.mT) / rows
        grad_y = projected_adjoint / rows if ctx.needs_input_grad[1] else None
        return grad_x, grad_y, None


def fit_augmented_qr(x, y, strength):
    """Fit one joint ridge per value-code coordinate and recover the free intercept."""
    if x.ndim != 3 or min(x.shape) < 1 or y.shape != (x.size(0), x.size(2)):
        raise ValueError("expected x [S, columns, coordinates] and y [S, coordinates]")
    if x.dtype != y.dtype or x.dtype not in (torch.float32, torch.float64) or x.device != y.device:
        raise ValueError("ridge inputs must share a device and FP32 or FP64 dtype")
    if not isfinite(strength) or strength <= 0:
        raise ValueError("ridge strength must be finite and positive")
    x_mean, y_mean = x.mean(0), y.mean(0)
    centered_x = (x - x_mean).permute(2, 0, 1)
    centered_y = (y - y_mean).T.unsqueeze(-1)
    slopes = _CenteredQRSolve.apply(centered_x, centered_y, strength).squeeze(-1).T
    intercept = y_mean - (x_mean * slopes).sum(0)
    if not bool(torch.isfinite(slopes).all() & torch.isfinite(intercept).all()):
        raise FloatingPointError("augmented QR produced a nonfinite ridge fit")
    return Ridge(slopes, intercept)


def sample_ridge_rows(n: int, maximum: int, generator: torch.Generator | None) -> Tensor | None:
    if n <= maximum:
        return None
    # Permute the legal S prefix, never the combined S/R/Q rectangle.
    return torch.randperm(n, generator=generator, device="cpu")[:maximum]


def fit_cell_ridge(x, y, strength, maximum, generator=None) -> tuple[Ridge, int]:
    if x.shape[0] != y.shape[0]:
        raise ValueError("ridge inputs must cover exactly the same legal S rows")
    sampled = sample_ridge_rows(len(y), maximum, generator)
    if sampled is not None:
        sampled = sampled.to(x.device)
        x, y = x.index_select(0, sampled), y.index_select(0, sampled)
    return fit_augmented_qr(x, y, strength), len(y)
