"""Experimental benchmark constraints; all arrays and databases are fixtures."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "historical_benchmark",
    Path(__file__).resolve().parents[1] / "scripts/benchmark_historical_sessions.py",
)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_personal_tree_weights_are_bounded_and_improve_calibration_without_changing_trees():
    predictions = np.array([[0, 10], [0, 10], [0, 10]], float)
    original = predictions.copy()
    truth = np.array([2.5, 2.5, 2.5])
    weights = benchmark.tree_weights(predictions, truth, np.ones(3))
    assert weights.sum() == pytest.approx(1)
    assert (weights >= 0.25 - 1e-7).all()
    assert (weights <= 1 + 1e-7).all()
    assert np.mean((predictions @ weights - truth) ** 2) < np.mean(
        (predictions.mean(axis=1) - truth) ** 2
    )
    np.testing.assert_array_equal(predictions, original)
    opposite = benchmark.tree_weights(predictions, 10 - truth, np.ones(3))
    assert weights[0] > weights[1]
    assert opposite[0] < opposite[1]


def test_indistinguishable_trees_keep_equal_weights():
    predictions = np.tile(np.array([1, 2, 3])[:, None], (1, 5))
    weights = benchmark.tree_weights(predictions, [2, 3, 4], np.ones(3))
    np.testing.assert_allclose(weights, np.full(5, 0.2), atol=1e-7)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_tree_weight_calibration_rejects_nonfinite_values(value):
    with pytest.raises(ValueError):
        benchmark.tree_weights([[value, 1]], [2], [1])


def test_matched_comparison_excludes_sessions_not_seen_by_every_method():
    common = {"player_id": "a", "session_id": "common", "reported": 4, "predicted": 5}
    extra = {"player_id": "a", "session_id": "extra", "reported": 4, "predicted": 10}
    summaries = benchmark.matched_summary(
        {"first": [common, extra], "second": [common]}
    )
    assert all(r["session_count"] == 1 and r["mae_0_10"] == 1 for r in summaries)


def test_public_kernel_methods_accept_centered_inputs_and_keep_future_dates_out(
    monkeypatch,
):
    frame = pd.DataFrame(
        {
            "player_id": ["fixture"] * 24,
            "session_id": pd.date_range("2020-01-01", periods=24).strftime("%Y-%m-%d"),
            "session_rpe_0_10": np.tile([2, 4, 6, 8], 6),
            "duration_s": np.tile([300, 100, 400, 200], 6),
        }
    )
    monkeypatch.setattr(benchmark.pd, "read_csv", lambda _: frame.copy())
    monkeypatch.setattr(benchmark, "algorithms", lambda: [])
    report = benchmark.benchmark_public(Path("fixture.csv"))
    assert len(report["results"]) == 3
    for method in report["results"]:
        assert method["session_count"] == 9
        for row in method["predictions"]:
            assert all(date < row["session_id"] for _, date in row["training_sessions"])
            assert np.isfinite(row["predicted"]) and 0 <= row["predicted"] <= 10
