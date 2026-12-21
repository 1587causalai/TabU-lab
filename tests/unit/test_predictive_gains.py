"""Public scoring contract: independent formulas, numeric extremes and CLI routing."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tabu_lab.cli import main
from tabu_lab.evaluation.predictive_gains import evaluate_numeric, gain_protocol


def test_default_scores_match_independent_formulas_and_optional_asinh():
    support = np.array([-3.0, -1.0, 1.0, 5.0])
    y, pred = np.array([-2.0, 0.0, 3.0, 8.0]), np.array([-1.0, 1.0, 2.0, 4.0])
    result = evaluate_numeric(support, y, pred)
    assert "s_asinh" not in result
    assert result["reference"]["location"] == 0
    assert result["reference"]["scale"] == 2
    assert result["r2"] == pytest.approx(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
    for name, loss in [("s_log", np.log1p), ("s_asinh", np.arcsinh)]:
        result = evaluate_numeric(support, y, pred, include_asinh=True)
        expected = 1 - loss(((y - pred) / 2) ** 2).mean() / loss((y / 2) ** 2).mean()
        assert result[name] == pytest.approx(expected)
        assert result[name + "_status"] == "ok"


def test_shared_support_baseline_and_unit_converted_floor():
    args = [np.array([0.0, 0.0, 0.0, 2.0]), np.array([1.0, 2.0]), np.array([0.0, 1.0])]
    original = evaluate_numeric(*args, scale_floor=1, include_asinh=True)
    changed = evaluate_numeric(*[a * -10 + 7 for a in args], scale_floor=10, include_asinh=True)
    assert original["reference"]["floor_active"]
    for key in ["r2", "s_log", "s_asinh"]:
        assert changed[key] == pytest.approx(original[key])
    baseline = evaluate_numeric(args[0], args[1], [0, 0], scale_floor=1, include_asinh=True)
    assert baseline["s_log"] == baseline["s_asinh"] == 0


def test_constant_query_and_perfect_predictions_are_explicit_not_clipped():
    result = evaluate_numeric([2, 2], [2, 2], [2, 2], include_asinh=True)
    assert result["r2"] is result["s_log"] is result["s_asinh"] is None
    assert result["r2_status"] == "constant_query_target"
    assert result["s_log_status"] == "zero_baseline_loss"
    json.dumps(result, allow_nan=False)
    perfect = evaluate_numeric([0, 1], [2, 3], [2, 3], include_asinh=True)
    assert perfect["r2"] == perfect["s_log"] == perfect["s_asinh"] == 1


def test_extreme_finite_residuals_keep_both_gains_representable():
    result = evaluate_numeric(
        [-1, 1], [1.7e308, -1.7e308], [-1.7e308, 1.7e308], scale_floor=1e-300, include_asinh=True
    )
    assert result["r2"] == pytest.approx(-3)
    for name in ["s_log", "s_asinh"]:
        assert np.isfinite(result[name]) and result[name] < 0


@pytest.mark.parametrize("pred", [[1], [1, np.nan], [[1, 2]]])
def test_invalid_predictions_do_not_silently_change_query_coverage(pred):
    with pytest.raises(ValueError):
        evaluate_numeric([0, 1], [1, 2], pred)


def test_weights_and_independent_query_calibration():
    result = evaluate_numeric([0, 2, 4], [10, 20], [12, 19], weights=[1, 3], include_asinh=True)
    assert result["reference"]["location"] == 2
    assert result["reference"]["scale"] == 2
    y, p, w = np.array([10, 20]), np.array([12, 19]), np.array([0.25, 0.75])
    assert result["r2"] == pytest.approx(
        1 - np.dot(w, (y - p) ** 2) / np.dot(w, (y - np.dot(w, y)) ** 2)
    )
    assert result["s_log"] == pytest.approx(
        1 - np.dot(w, np.log1p(((y - p) / 2) ** 2)) / np.dot(w, np.log1p(((y - 2) / 2) ** 2))
    )


def test_installed_cli_defaults_and_optional_switch(tmp_path, capsys):
    inputs = tmp_path / "predictions.npz"
    np.savez(inputs, support_y=[0, 1, 2], query_y=[1, 3], predictions=[1.5, 2.5])
    assert main(["evaluate", "numeric", "--input", str(inputs)]) == 0
    default = json.loads(capsys.readouterr().out)
    assert "r2" in default and "s_log" in default and "s_asinh" not in default
    output = tmp_path / "gains.json"
    assert (
        main(
            [
                "evaluate",
                "numeric",
                "--input",
                str(inputs),
                "--include-asinh",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert "s_asinh" in json.loads(output.read_text())
    with pytest.raises(SystemExit, match="2"):
        main(["evaluate", "numeric", "--input", str(inputs), "--output", str(output)])


def test_gain_protocol_freezes_new_defaults_and_optional_choice():
    default = gain_protocol()
    assert default["include_asinh"] is False
    assert gain_protocol(include_asinh=True)["include_asinh"] is True
    assert gain_protocol(scale_floor=0.01)["scale_floor"] == 0.01
    with pytest.raises(ValueError):
        gain_protocol(scale_floor=0)
