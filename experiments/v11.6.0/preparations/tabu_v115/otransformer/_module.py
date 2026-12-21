"""Shared input and state-dict contracts; no application-specific dependency."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch
from torch import Tensor, nn

from .config import OTransformerConfig


_finite_batch: ContextVar[list | None] = ContextVar("otransformer_finite_batch", default=None)


@contextmanager
def deferred_finite_checks():
    """Coalesce CUDA predicate transfers, never omit a finite check.

    This scope must end before backward or any parameter/state mutation. Ordinary
    component calls remain eager. Nested scopes share their outer collection.
    """
    if _finite_batch.get() is not None:
        yield
        return
    pending = []
    token = _finite_batch.set(pending)
    try:
        yield
        by_device = {}
        for index, (condition, _) in enumerate(pending):
            by_device.setdefault(condition.device, []).append(index)
        passed = [True] * len(pending)
        for indices in by_device.values():
            flags = torch.stack([pending[i][0] for i in indices]).cpu().tolist()
            for index, flag in zip(indices, flags, strict=True):
                passed[index] = flag
        for good, (_, name) in zip(passed, pending, strict=True):
            if not good:
                raise FloatingPointError(f"nonfinite {name}")
    finally:
        _finite_batch.reset(token)


def require_finite(value: Tensor, name: str) -> None:
    if torch.compiler.is_compiling():
        return
    condition = torch.isfinite(value).all()
    pending = _finite_batch.get()
    if pending is not None and value.device.type in ("cuda", "mps"):
        pending.append((condition, name))
        return
    if not bool(condition):
        raise FloatingPointError(f"nonfinite {name}")


def require_dtype(dtype: torch.dtype | None) -> None:
    if (torch.get_default_dtype() if dtype is None else dtype) not in (
        torch.float32,
        torch.float64,
    ):
        raise ValueError("the reference supports float32 and float64 only")


def validate_mask(mask: Tensor | None, shape: tuple[int, ...], x: Tensor, name: str) -> None:
    if mask is not None and (
        mask.dtype != torch.bool or tuple(mask.shape) != shape or mask.device != x.device
    ):
        raise ValueError(f"{name} must be boolean, shape {shape}, on the input device")


class ConfiguredModule(nn.Module):
    """Bind ordinary state dicts to an exact component and mathematical config."""

    def __init__(self, config: OTransformerConfig) -> None:
        super().__init__()
        self.config = config

    def get_extra_state(self) -> dict[str, Any]:
        return {
            "format": "otransformer.headwise.v2",
            "component": type(self).__name__,
            "config": self.config.to_dict(),
        }

    def set_extra_state(self, state: Any) -> None:
        if state != self.get_extra_state():
            raise ValueError("OTransformer component/configuration identity mismatch")

    def _check_subtree_identity(self, state_dict: Mapping[str, Any], prefix: str = "") -> None:
        for name, module in self.named_modules():
            if isinstance(module, ConfiguredModule):
                key = prefix + (f"{name}._extra_state" if name else "_extra_state")
                if state_dict.get(key) != module.get_extra_state():
                    raise ValueError(f"OTransformer configuration identity mismatch: {key}")

    def _load_from_state_dict(
        self,
        state_dict: Mapping[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # Ordinary parent modules bypass our public load_state_dict override.
        # Preflight this entire configured subtree before its first parameter copy.
        # We cannot make unrelated parameters on an arbitrary parent transactional.
        self._check_subtree_identity(state_dict, prefix)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False
    ) -> Any:
        # Check identities throughout the tree before PyTorch copies any weights.
        # Even strict=False must not silently turn old/tied/token-level weights
        # into a compatible checkpoint. Explicit weight transfer is a different API.
        self._check_subtree_identity(state_dict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)
