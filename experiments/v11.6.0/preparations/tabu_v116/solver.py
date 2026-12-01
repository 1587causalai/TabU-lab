"""Algorithm A: a global prior, one table-local PCA and two packed local moments."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from preparations.tabu_v115.shared_ridge import SharedRidge, _strict_fp32_matmul, fit_shared_ridge


class _PrincipalSubspace(torch.autograd.Function):
    """Horizontal derivative of a spectral subspace; rotations within it are immaterial."""

    @staticmethod
    def forward(ctx, normalized_fit, rank):
        # SVD on the design avoids squaring its condition number by first forming Z.T @ Z.
        with _strict_fp32_matmul(normalized_fit.device):
            left, singular, right_t = torch.linalg.svd(normalized_fit, full_matrices=False)
        tolerance = 16 * torch.finfo(normalized_fit.dtype).eps * singular[0]
        keep = min(rank, int((singular > tolerance).sum()))
        # Shrink across any staircase of closely spaced singular values so gaps stay > tolerance.
        while 0 < keep < len(singular) and (singular[keep - 1] - singular[keep]) <= tolerance:
            keep -= 1
        ctx.keep = keep
        ctx.save_for_backward(left, singular, right_t)
        return right_t[:keep].T

    @staticmethod
    def backward(ctx, grad_top):
        left, singular, right_t = ctx.saved_tensors
        k = ctx.keep
        if k == 0:
            return left.new_zeros((left.shape[0], right_t.shape[1])), None
        top, rest = right_t[:k], right_t[k:]
        gaps = (singular[:k][None, :] - singular[k:, None]) * (singular[:k][None, :] + singular[k:, None])
        damping = (1e-3 * singular[0].square()).square()
        cross = (rest @ grad_top) * (gaps / (gaps.square() + damping))
        grad = (left[:, k:] * singular[k:]) @ cross @ top
        grad = grad + (left[:, :k] * singular[:k]) @ cross.T @ rest
        if right_t.shape[0] < right_t.shape[1]:
            orthogonal = grad_top - right_t.T @ (right_t @ grad_top)
            grad = grad + (left[:, :k] / singular[:k]) @ orthogonal.T
        return grad, None


def whitening_projection(normalized_fit, rank, ridge_strength):
    basis = _PrincipalSubspace.apply(normalized_fit, rank)
    if basis.shape[1]:
        # Keeping the within-subspace metric differentiable also covers repeated eigenvalues.
        with _strict_fp32_matmul(normalized_fit.device):
            projected = normalized_fit @ basis
            metric = projected.T @ projected / len(projected)
            identity = torch.eye(len(metric), dtype=metric.dtype, device=metric.device)
            factor = torch.linalg.cholesky((metric + metric.T) / 2 + ridge_strength * identity)
            projection = torch.linalg.solve_triangular(factor, basis.T, upper=False).T
    else:
        projection = basis
    return F.pad(projection, (0, min(rank, normalized_fit.shape[1]) - basis.shape[1]))


def local_design(normalized, projection):
    return F.pad(normalized @ projection, (1, 0), value=1.0)


@dataclass(frozen=True)
class LocalCache:
    prior: SharedRidge
    projection: Tensor
    reference_design: Tensor
    residuals: Tensor
    outer: Tensor
    cross: Tensor


def _symmetric_gather(width, device):
    row, col = torch.tril_indices(width, width, device=device)
    table = torch.empty((width, width), dtype=torch.long, device=device)
    pos = torch.arange(len(row), device=device)
    table[row, col] = pos
    table[col, row] = pos
    return table.reshape(-1)


def pack_rows(design, residuals):
    row, col = torch.tril_indices(design.shape[1], design.shape[1], device=design.device)
    outer = design[:, row] * design[:, col]
    cross = (design[:, :, None] * residuals[:, None, :]).flatten(1)
    return outer, cross


def effective_prior_ridge(num_rows, width, settings):
    """Scale prior penalty with d/n so small high-dimensional tables do not interpolate residuals."""
    dim_scale = getattr(settings, "prior_dim_scale", 0.0)
    return settings.ridge + dim_scale * (width / num_rows)


def fit_local(features, targets, ref_features, ref_targets, settings):
    """Fit every local target against the same full prior returned for Query prediction."""
    if (ref_features is None) != (ref_targets is None):
        raise ValueError("reference features and targets must be supplied together")
    n_fit = min(len(features), settings.ridge_max_fit_rows)
    prior_ridge = effective_prior_ridge(n_fit, features.shape[1], settings)
    prior = fit_shared_ridge(features, targets, prior_ridge, settings.ridge_max_fit_rows)
    selected = features[prior.fit_indices]
    normalized_fit = prior.normalize(selected)
    if ref_features is None:
        ref_features, ref_targets = selected, targets[prior.fit_indices]
        normalized_ref = normalized_fit
    else:
        normalized_ref = prior.normalize(ref_features)
    residuals = ref_targets - prior(ref_features)
    projection = whitening_projection(normalized_fit, settings.rank, settings.ridge)
    reference_design = local_design(normalized_ref, projection)
    outer, cross = pack_rows(reference_design, residuals)
    return LocalCache(prior, projection, reference_design, residuals, outer, cross)


@dataclass(frozen=True)
class FitLooDiagnostics:
    leverage: Tensor
    protected_residuals: Tensor


@torch.no_grad()
def diagnose_fit_loo(prior, fit_features, fit_targets, *, floor=0.1):
    """Historical PRESS diagnostic on the original Fit block. Excludes independent References."""
    if not 0 < floor <= 1:
        raise ValueError("LOO diagnostic floor must be in (0, 1]")
    index = prior.fit_indices
    x, y = fit_features[index], fit_targets[index]
    leverage = 1 / len(index) + prior.leverage(x)
    protected = (y - prior(x)) / (1 - leverage[:, None]).clamp_min(floor)
    return FitLooDiagnostics(leverage, protected)


def solve_packed(
    weights, outer, cross, query_design, intercept_penalty, slope_penalty, sink_weight=None
):
    m, width = query_design.shape
    penalties = query_design.new_full((width,), slope_penalty)
    penalties[0] = intercept_penalty
    diag = penalties.expand(m, width)
    if sink_weight is not None:
        if isinstance(sink_weight, Tensor):
            sink = sink_weight.to(dtype=penalties.dtype, device=penalties.device)
        else:
            sink = penalties.new_tensor(sink_weight)
        if sink.ndim == 1:
            sink = sink[:, None]
        diag = diag + sink
    gather = _symmetric_gather(width, outer.device)
    with _strict_fp32_matmul(query_design.device):
        gram = (weights @ outer)[:, gather].reshape(m, width, width)
        gram = gram + torch.diag_embed(diag)
        rhs = (weights @ cross).reshape(m, width, -1)
        factor = torch.linalg.cholesky(gram)
        coefficients = torch.cholesky_solve(rhs, factor)
        correction = (query_design[:, None, :] @ coefficients).squeeze(1)
    return correction, coefficients


def local_readout(cache, features, weights, intercept_penalty, slope_penalty, sink_weight=None):
    base = cache.prior(features)
    design = local_design(cache.prior.normalize(features), cache.projection)
    correction, coefficients = solve_packed(
        weights,
        cache.outer,
        cache.cross,
        design,
        intercept_penalty,
        slope_penalty,
        sink_weight=sink_weight,
    )
    return base, base + correction, coefficients
