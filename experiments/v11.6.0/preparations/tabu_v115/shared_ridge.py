"""One centered design, one FP32 Cholesky factor, all target-code coordinates."""

from contextlib import contextmanager
from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor


@contextmanager
def _strict_fp32_matmul(device: torch.device):
    """Force IEEE FP32 (no autocast, no TF32) during closed-form Ridge solves."""
    restore_tf32 = None
    if device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32:
        restore_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.autocast(device_type=device.type, enabled=False):
            yield
    finally:
        if restore_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True


@dataclass(frozen=True)
class SharedRidge:
    center: Tensor
    scale: Tensor
    slopes: Tensor
    intercept: Tensor
    factor: Tensor
    fit_indices: Tensor

    def normalize(self, features):
        return (features - self.center) / self.scale

    def __call__(self, features):
        with _strict_fp32_matmul(features.device):
            return self.intercept + self.normalize(features) @ self.slopes

    def leverage(self, features):
        z = self.normalize(features) / sqrt(len(self.fit_indices))
        white = torch.linalg.solve_triangular(self.factor, z.T.contiguous(), upper=False)
        return white.square().sum(0)


def fit_shared_ridge(features, codes, strength, max_rows, generator=None):
    if features.ndim != 2 or codes.ndim != 2 or features.shape[0] != len(codes):
        raise ValueError("expected one design row and target code per fitted row")
    if min(len(codes), max_rows) < 1 or strength <= 0:
        raise ValueError("shared Ridge needs fitted rows and a positive penalty")
    if features.dtype != torch.float32 or codes.dtype != torch.float32:
        raise TypeError("the V11.3 Ridge expects FP32 features and target codes")
    n, width = features.shape
    if n > max_rows:
        # Inference on a fixed Context must be deterministic even above the cap.
        if generator is None:
            generator = torch.Generator(device="cpu").manual_seed(0)
        index = torch.randperm(n, generator=generator, device="cpu")[:max_rows].to(features.device)
        features, codes = features[index], codes[index]
    else:
        index = torch.arange(n, device=features.device)
    with _strict_fp32_matmul(features.device):
        center, intercept = features.mean(0), codes.mean(0)
        centered = features - center
        scale = (centered.square().mean() + 1e-8).sqrt()
        z = centered / scale
        gram = (z.T @ z) / len(z)
        gram = gram + strength * torch.eye(width, device=z.device, dtype=z.dtype)
        factor = torch.linalg.cholesky(gram)
        rhs = (z.T @ (codes - intercept)) / len(z)
        lower_solution = torch.linalg.solve_triangular(factor, rhs, upper=False)
        slopes = torch.linalg.solve_triangular(factor.T, lower_solution, upper=True)
    return SharedRidge(center, scale, slopes, intercept, factor, index)
