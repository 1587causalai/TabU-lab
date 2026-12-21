"""Weightless contract unit tests for tabu_lab.models.v11_inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
import torch

from tabu_lab.models.v11_inference import CodecSettings, V11Settings, build_v11
from tabu_lab.models.v11_inference.cli import (
    CHECKPOINT_SHA,
    EXPECTED_SOURCE_MANIFEST_SHA256,
    EXPECTED_WEIGHTS_SHA256,
    predict,
    predict_files,
    validate_and_read_csv_pair,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "examples" / "v11-inference"
PROVENANCE_PATH = (
    REPO_ROOT / "src" / "tabu_lab" / "models" / "v11_inference" / "PROVENANCE.json"
)


@pytest.fixture(scope="module")
def tiny_v11_cpu_model():
    torch.manual_seed(17)
    settings = V11Settings(row_rounds=1, column_rounds=1, codec=CodecSettings())
    return build_v11(settings, "cpu", fused_column_read=False).eval().requires_grad_(False)


def test_provenance_manifest_constants() -> None:
    prov = json.loads(PROVENANCE_PATH.read_text(encoding="utf-8"))
    assert prov["parent_checkpoint"]["sha256"] == CHECKPOINT_SHA
    assert prov["inference_weights_contract"]["sha256"] == EXPECTED_WEIGHTS_SHA256
    assert (
        prov["inference_weights_contract"]["source_manifest_sha256"]
        == EXPECTED_SOURCE_MANIFEST_SHA256
    )
    assert prov["inference_weights_contract"]["git_tracked"] is False


@pytest.mark.parametrize(
    ("fixture_name", "task", "expected_cols"),
    [
        ("binary.csv", "classification", 2),
        ("multiclass.csv", "classification", 3),
        ("regression.csv", "regression", None),
    ],
)
def test_random_init_forward_shapes_and_simplex(
    tiny_v11_cpu_model, fixture_name: str, task: str, expected_cols: int | None
) -> None:
    support, query, features = validate_and_read_csv_pair(
        EXAMPLES_DIR / fixture_name, EXAMPLES_DIR / "query.csv", "target"
    )
    out, classes, fit_rows = predict(
        tiny_v11_cpu_model, support, query, features, "target", task
    )
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    assert fit_rows >= 2
    if expected_cols is not None:
        assert len(classes) == expected_cols
        assert out.shape == (len(query), expected_cols)
        assert torch.allclose(out.sum(dim=-1), torch.ones(len(query)), atol=1e-5)
    else:
        assert classes == []
        assert out.shape == (len(query),)


def test_query_inductive_batch_and_permutation_invariance(tiny_v11_cpu_model) -> None:
    support, query, features = validate_and_read_csv_pair(
        EXAMPLES_DIR / "regression.csv", EXAMPLES_DIR / "query.csv", "target"
    )
    full_out, _, _ = predict(
        tiny_v11_cpu_model, support, query, features, "target", "regression"
    )
    rev_out, _, _ = predict(
        tiny_v11_cpu_model,
        support,
        list(reversed(query)),
        features,
        "target",
        "regression",
    )
    assert torch.allclose(full_out.flip(0), rev_out, atol=1e-5, rtol=1e-5)

    single_out, _, _ = predict(
        tiny_v11_cpu_model, support, [query[2]], features, "target", "regression"
    )
    assert torch.allclose(single_out[0], full_out[2], atol=1e-5, rtol=1e-5)


def test_csv_leakage_and_overwrite_guards(tmp_path: Path) -> None:
    leaked_query = tmp_path / "query_with_target.csv"
    leaked_query.write_text(
        (EXAMPLES_DIR / "binary.csv").read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Query CSV columns must match"):
        validate_and_read_csv_pair(EXAMPLES_DIR / "binary.csv", leaked_query, "target")

    existing_out = tmp_path / "already_exists.csv"
    existing_out.write_text("x\n", encoding="utf-8")
    ns = argparse.Namespace(
        bundle=tmp_path / "missing_bundle",
        support=EXAMPLES_DIR / "binary.csv",
        query=EXAMPLES_DIR / "query.csv",
        target="target",
        task="classification",
        output=existing_out,
    )
    with pytest.raises(ValueError, match="Output file already exists"):
        predict_files(ns)
