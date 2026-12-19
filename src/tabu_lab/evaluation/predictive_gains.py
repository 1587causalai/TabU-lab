"""Median-referenced logarithmic skill for real-valued predictions.

Fit one support-only reference per episode/target column and reuse it for
all compared models. The caller must declare a positive scale floor; the scale
is max(raw MAD, floor). Zero baseline loss remains explicitly undefined.
Only NumPy is required. No model fitting and no test-label calibration occur.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


class DegenerateReferenceError(ValueError):
    """The support MAD or effective scale is not representable as a finite float."""


@dataclass(frozen=True)
class Reference:
    location: float
    scale: float
    n_support: int
    raw_mad: float | None = None
    scale_floor: float | None = None

    @property
    def floor_active(self) -> bool | None:
        """Strict activation: raw MAD < floor; equality leaves the value unchanged.

        None is used only for manually constructed fixed-scale references in
        analytic checks. fit_reference always fills in the calibration fields.
        """
        if self.raw_mad is None or self.scale_floor is None:
            return None
        return self.raw_mad < self.scale_floor


@dataclass(frozen=True)
class SkillResult:
    score: float
    model_loss: float
    baseline_loss: float
    gain: float
    n_query: int
    status: str


def _vector(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional array.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains nonfinite values; no values are dropped.")
    return array


def _median(values: np.ndarray) -> float:
    """Midpoint median without overflow when the two middle values are large."""
    ordered = np.sort(values)
    n = ordered.size
    if n % 2:
        return float(ordered[n // 2])
    lo, hi = float(ordered[n // 2 - 1]), float(ordered[n // 2])
    if np.signbit(lo) == np.signbit(hi):
        return lo + (hi - lo) / 2.0
    return lo / 2.0 + hi / 2.0


def fit_reference(support_y: Any, *, scale_floor: float) -> Reference:
    """Fit median and max(raw MAD, a predeclared positive floor) on support only.

    scale_floor is REQUIRED, must be finite and strictly positive, and has the
    target's units. All models for this target must use the same value. Under
    y' = a*y+b, convert the floor to abs(a)*scale_floor to preserve the score.
    There is no MeanAD fallback, scale multiplier, or implicit numerical default.
    Constant nonempty support is valid and uses scale_floor.
    """
    y = _vector(support_y, "support_y")
    if isinstance(scale_floor, (bool, np.bool_)):
        raise ValueError("scale_floor must be a number, not a boolean.")
    try:
        floor = float(scale_floor)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("scale_floor must be positive and finite.") from exc
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("scale_floor must be positive and finite.")
    location = _median(y)
    with np.errstate(over="ignore", invalid="ignore"):
        deviations = np.abs(y - location)
        raw_mad = _median(deviations)
    # Some individual deviations can overflow despite finite inputs. The
    # reference remains usable only if the raw MAD itself is representable.
    if not np.isfinite(raw_mad) or raw_mad < 0:
        raise DegenerateReferenceError(
            "Support MAD is not representable as a finite nonnegative float. "
            "Convert target units and the floor together, or use higher precision."
        )
    scale = max(raw_mad, floor)
    return Reference(location, scale, int(y.size), raw_mad, floor)


def log_residual_loss(y_true: Any, y_pred: Any, scale: float) -> np.ndarray:
    """Compute log(1 + ((y-p)/s)^2), avoiding squaring/division overflow."""
    y, p = np.broadcast_arrays(
        np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    )
    s = float(scale)
    if not np.isfinite(s) or s <= 0:
        raise ValueError("scale must be positive and finite.")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(p)):
        raise ValueError("Targets and predictions must be finite.")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        residual = y - p
        log_abs = np.log(np.abs(residual))
        # An overflowing difference of finite numbers has opposite-sign terms.
        fallback = np.logaddexp(np.log(np.abs(y)), np.log(np.abs(p)))
        log_abs = np.where(np.isinf(residual), fallback, log_abs)
        losses = np.logaddexp(0.0, 2.0 * (log_abs - np.log(s)))
    if not np.all(np.isfinite(losses)):
        raise FloatingPointError("Loss calculation produced a nonfinite value.")
    return losses


def _score_with_reference(
    query_y: Any,
    predictions: Any,
    reference: Reference,
    weights: Any | None = None,
    *,
    loss_function=log_residual_loss,
) -> SkillResult:
    """Evaluate a common query set; optional nonnegative weights are fixed ex ante.

    Invalid predictions raise an error rather than changing the evaluation set.
    A zero denominator returns NaN with a status, including a perfect constant
    case; the scale floor is not added to this denominator and no clipping occurs.
    """
    y = _vector(query_y, "query_y")
    p = _vector(predictions, "predictions")
    if y.shape != p.shape:
        raise ValueError("query_y and predictions must have identical shapes.")
    if not np.isfinite(reference.location):
        raise ValueError("reference.location must be finite.")
    if weights is None:
        w = np.full(y.size, 1.0 / y.size)
    else:
        w = _vector(weights, "weights")
        if w.shape != y.shape or np.any(w < 0) or not np.any(w > 0):
            raise ValueError(
                "weights must match the query shape and be nonnegative with positive sum."
            )
        w = w / np.max(w)
        w = w / np.sum(w)
    model = loss_function(y, p, reference.scale)
    baseline = loss_function(y, reference.location, reference.scale)
    a = float(np.dot(w, model))
    b = float(np.dot(w, baseline))
    gain = float(np.dot(w, baseline - model))
    if b == 0.0:
        return SkillResult(float("nan"), a, b, gain, int(y.size), "zero_baseline_loss")
    with np.errstate(over="ignore", invalid="ignore"):
        score = float(np.float64(gain) / np.float64(b))
    if not np.isfinite(score):
        return SkillResult(score, a, b, gain, int(y.size), "ratio_overflow")
    return SkillResult(score, a, b, gain, int(y.size), "ok")


def asinh_residual_loss(y_true: Any, y_pred: Any, scale: float) -> np.ndarray:
    """Candidate arsinh(((y-p)/s)^2), evaluated without squaring overflow.

    This is not arsinh((y-p)/s)^2. With t=log(((y-p)/s)^2), use
    arsinh(exp(t)) for t<=0 and t+log(1+sqrt(1+exp(-2t))) for t>0.
    Only nonpositive exponential arguments are evaluated. As with the log
    kernel, losses below float64's representable range can underflow to zero.
    """
    y, p = np.broadcast_arrays(
        np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    )
    s = float(scale)
    if not np.isfinite(s) or s <= 0:
        raise ValueError("scale must be positive and finite.")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(p)):
        raise ValueError("Targets and predictions must be finite.")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore", under="ignore"):
        residual = y - p
        log_abs = np.log(np.abs(residual))
        fallback = np.logaddexp(np.log(np.abs(y)), np.log(np.abs(p)))
        log_abs = np.where(np.isinf(residual), fallback, log_abs)
        t = 2.0 * (log_abs - np.log(s))
        losses = np.empty_like(t)
        small = t <= 0.0
        losses[small] = np.arcsinh(np.exp(t[small]))
        large = t[~small]
        losses[~small] = large + np.log1p(np.sqrt(1.0 + np.exp(-2.0 * large)))
    if not np.all(np.isfinite(losses)):
        raise FloatingPointError("Loss calculation produced a nonfinite value.")
    return losses


# Kernels adapted from the P03 LogSkill v5 reference and asinh candidate.
# The paper's frozen implementation and historical experiment identities stay separate.
DEFAULT_SCALE_FLOOR = 1e-12  # Declared in original target units; convert with target units.
PROTOCOL = "tabu.numeric-predictive-gains.v1"


def gain_protocol(*, scale_floor=DEFAULT_SCALE_FLOOR, include_asinh=False):
    # Validate before any inference, including runs with no numeric task.
    fit_reference([0.0], scale_floor=scale_floor)
    if not isinstance(include_asinh, bool):
        raise ValueError("include_asinh must be boolean")
    return {
        "version": PROTOCOL,
        "scale_floor": float(scale_floor),
        "include_asinh": include_asinh,
        "calibration": "support-median/raw-MAD-with-positive-floor",
        "scale_units": "original-target-units",
        "r2_constant_target": "undefined",
    }


def _r2(y, p, weights):
    if len(y) < 2:
        return None, "insufficient_query"
    if np.all(y == y[0]):
        return None, "constant_query_target"
    # Center and subtract in scaled coordinates to avoid overflowing finite inputs.
    magnitude = max(float(np.max(np.abs(y))), float(np.max(np.abs(p))))
    ys, ps = y / magnitude, p / magnitude
    centered = ys - float(np.dot(weights, ys))
    denominator = float(np.dot(weights, centered * centered))
    if denominator == 0.0:
        return None, "unrepresentable_query_variance"
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        value = float(1 - np.float64(np.dot(weights, (ys - ps) ** 2)) / denominator)
    return (value, "ok") if np.isfinite(value) else (None, "ratio_overflow")


def evaluate_numeric(
    support_y,
    query_y,
    predictions,
    *,
    scale_floor=DEFAULT_SCALE_FLOOR,
    include_asinh=False,
    weights=None,
):
    """Default R² and S_log; opt-in S_asinh, sharing one support-only reference.

    Scores are for numerical targets in decoded original units. The declared
    default floor is 1e-12 target units, configurable before evaluation. Undefined
    scores serialize as null with a status. No model selection or training occurs.
    """
    from dataclasses import asdict

    protocol = gain_protocol(scale_floor=scale_floor, include_asinh=include_asinh)
    reference = fit_reference(support_y, scale_floor=scale_floor)
    y, p = _vector(query_y, "query_y"), _vector(predictions, "predictions")
    log = _score_with_reference(y, p, reference, weights)
    if weights is None:
        w = np.full(y.size, 1 / y.size)
    else:
        w = _vector(weights, "weights") / np.max(weights)
        w = w / w.sum()
    r2, r2_status = _r2(y, p, w)
    result = {
        "protocol": protocol,
        "reference": asdict(reference) | {"floor_active": reference.floor_active},
        "n_query": len(y),
        "r2": r2,
        "r2_status": r2_status,
    }
    scores = {"s_log": log}
    if include_asinh:
        scores["s_asinh"] = _score_with_reference(
            y, p, reference, weights, loss_function=asinh_residual_loss
        )
    for name, score in scores.items():
        result[name] = score.score if score.status == "ok" else None
        result[name + "_status"] = score.status
        result[name + "_losses"] = {
            "model": score.model_loss,
            "baseline": score.baseline_loss,
            "unnormalized_gain": score.gain,
        }
    return result
