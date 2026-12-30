"""Evaluation boundaries; fixture answers never enter real benchmark reports."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location(
    "family_benchmark", SCRIPTS / "benchmark_model_families.py"
)
benchmark = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(SCRIPTS))
try:
    spec.loader.exec_module(benchmark)
finally:
    sys.path.pop(0)


def test_rejects_participant_leakage_and_future_training_sessions():
    groups = np.array(["a", "a", "b", "b"])
    with pytest.raises(ValueError, match="Participant leakage"):
        benchmark.validate_split(np.array([0]), np.array([1]), groups)
    benchmark.validate_split(np.array([0, 1]), np.array([2, 3]), groups)
    dates = np.array(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"])
    benchmark.validate_split(np.array([0, 1]), np.array([2, 3]), groups, dates)
    with pytest.raises(ValueError, match="chronological"):
        benchmark.validate_split(np.array([3]), np.array([1]), groups, dates)


def test_metrics_equalize_players_instead_of_counting_their_rows():
    score = benchmark.reg_metrics([0] * 10, [2] + [0] * 9, ["a"] + ["b"] * 9, 6)
    assert score["mae"] == 1
    assert score["within_one_fraction"] == 0.5
    with pytest.raises(ValueError):
        benchmark.reg_metrics([0], [np.inf], ["a"], 6)


def test_balanced_classifier_training_uses_equal_runner_counts_deterministically():
    groups = np.array(["a"] * 2 + ["b"] * 7 + ["c"] * 5)
    first = benchmark.balanced_training_indices(groups)
    np.testing.assert_array_equal(first, benchmark.balanced_training_indices(groups))
    assert np.unique(groups[first], return_counts=True)[1].tolist() == [2, 2, 2]


def test_scaling_and_fitting_do_not_access_unseen_rows():
    x = np.array([[0.0], [1.0], [2.0]])
    prediction = benchmark.fit_regressor(
        DummyRegressor(), x, np.array([1.0, 2.0, 3.0]), np.array(["a"] * 3)
    )
    np.testing.assert_allclose(prediction(np.array([[1e9], [-1e9]])), [2, 2])


def test_inner_choice_cannot_use_outer_answers(monkeypatch):
    # The callback records every answer exposed during selection/refits. Outer
    # test answers change only scores; they cannot alter frozen predictions or
    # the inner-selected family. Continuous feedback legitimately uses them later.
    monkeypatch.setattr(
        benchmark,
        "regression_specs",
        lambda: {
            "mean": [DummyRegressor()],
            "random_forest_current": [DummyRegressor(strategy="median")],
        },
    )
    x = np.arange(16, dtype=float).reshape(-1, 1)
    groups = np.repeat(np.arange(8), 2)
    folds = [(np.arange(12), np.arange(12, 16))]
    y = np.arange(16, dtype=float) % 5
    first = benchmark.evaluate_regression("fixture", x, y, groups, folds, (0, 10), 6)
    changed = y.copy()
    changed[12:] = 10
    second = benchmark.evaluate_regression(
        "fixture", x, changed, groups, folds, (0, 10), 6
    )
    assert (
        first["diagnostics"][0]["inner_candidates"]
        == second["diagnostics"][0]["inner_candidates"]
    )
    assert [r["predicted"] for r in first["predictions"]] == [
        r["predicted"] for r in second["predictions"]
    ]


def test_failed_candidates_are_reported_without_zero_error():
    x = np.arange(8, dtype=float).reshape(-1, 1)

    class Broken:
        def get_params(self, deep=True):
            raise ValueError("fixture failure")

    index, scores = benchmark.tune_regressor(
        [Broken(), DummyRegressor()],
        x,
        np.ones(8),
        np.repeat("a", 8),
        [(np.arange(4), np.arange(4, 8))],
        (0, 10),
        6,
    )
    assert index == 1
    assert scores[0]["inner_mae"] is None
    assert "fixture failure" in scores[0]["error"]


def test_continuous_feedback_changes_only_forecasts_after_the_answer(monkeypatch):
    monkeypatch.setattr(
        benchmark,
        "regression_specs",
        lambda: {
            "mean": [DummyRegressor()],
            "random_forest_current": [DummyRegressor(strategy="median")],
        },
    )
    x = np.arange(16, dtype=float).reshape(-1, 1)
    groups = np.repeat("fixture", 16)
    dates = np.array([f"2020-01-{i + 1:02d}" for i in range(16)])
    y = np.ones(16)
    folds = [(np.arange(12), np.arange(12, 16))]
    first = benchmark.evaluate_regression(
        "fixture", x, y, groups, folds, (0, 10), 6, dates=dates
    )
    y[12] = 10
    second = benchmark.evaluate_regression(
        "fixture", x, y, groups, folds, (0, 10), 6, dates=dates
    )
    before = [r for r in first["predictions"] if r["family"] == "continuous_mean"]
    after = [r for r in second["predictions"] if r["family"] == "continuous_mean"]
    assert before[0]["predicted"] == after[0]["predicted"]
    assert before[1]["predicted"] != after[1]["predicted"]
    assert all(r["latest_training_date"] < r["test_date"] for r in after)
