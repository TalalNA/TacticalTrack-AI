"""Prefix/solver controls. Artificial fixtures never enter athlete benchmarks."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location(
    "percentage_benchmark", SCRIPTS / "benchmark_personal_percentages.py"
)
benchmark = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(SCRIPTS))
try:
    spec.loader.exec_module(benchmark)
    from benchmark_historical_sessions import tree_weights as reference_solver
finally:
    sys.path.pop(0)


def test_prefixes_are_earliest_and_common_tail_never_changes():
    frame = pd.DataFrame({"speed_kmh": [17, 10, 19, 11, 18, 12, 16, 13, 15, 14]})
    for count, fraction in enumerate(benchmark.FRACTIONS, 1):
        training, test, common = benchmark.prefix_split(frame, fraction)
        assert training.speed_kmh.tolist() == list(range(10, 10 + count))
        assert test.speed_kmh.tolist() == list(range(10 + count, 20))
        assert common.speed_kmh.tolist() == [15, 16, 17, 18, 19]
        assert set(training.index).isdisjoint(test.index)


def test_fraction_rounding_is_upward_and_keeps_a_test_rating():
    frame = pd.DataFrame({"speed_kmh": [10, 11, 12]})
    for fraction in benchmark.FRACTIONS:
        training, test, _ = benchmark.prefix_split(frame, fraction)
        assert len(training) == int(np.ceil(3 * fraction))
        assert len(test) >= 1
    with pytest.raises(ValueError):
        benchmark.prefix_split(frame, 0)


@pytest.mark.parametrize("count", [1, 2, 4, 6])
def test_fast_weights_match_independent_constrained_optimizer(count):
    rng = np.random.default_rng(42 + count)
    matrix = rng.uniform(6, 20, (count, 16))
    truth = rng.uniform(6, 20, count)
    actual = benchmark.fast_tree_weights(matrix, truth)
    reference = reference_solver(matrix, truth, np.ones(count))
    np.testing.assert_allclose(actual, reference, atol=2e-6, rtol=0)
    assert actual.sum() == pytest.approx(1, abs=1e-10)
    assert (actual >= 0.5 / 16 - 1e-10).all()
    assert (actual <= 2 / 16 + 1e-10).all()


def test_single_answer_is_disclosed_as_constant_not_a_learned_relationship():
    calibration = pd.DataFrame(
        {"speed_kmh": [10], "height_cm": [180], "weight_kg": [75], "rpe_6_20": [9]}
    )
    test = pd.DataFrame(
        {"speed_kmh": [15, 16], "height_cm": [180, 180], "weight_kg": [75, 75]}
    )
    predictions, fallback = benchmark.personal_predictions(
        calibration, test, benchmark.INPUTS
    )
    assert fallback == "single_answer_or_constant_training_target"
    assert all(np.array_equal(p, [9, 9]) for p in predictions.values())


def test_future_answers_cannot_change_personal_training_or_predictions(monkeypatch):
    monkeypatch.setattr(benchmark, "algorithms", lambda: ["ridge"])
    calibration = pd.DataFrame(
        {
            "speed_kmh": [10, 11, 12],
            "height_cm": [180] * 3,
            "weight_kg": [75] * 3,
            "rpe_6_20": [8, 10, 12],
        }
    )
    test = pd.DataFrame(
        {
            "speed_kmh": [15, 16],
            "height_cm": [180] * 2,
            "weight_kg": [75] * 2,
            "rpe_6_20": [14, 16],
        }
    )
    before, _ = benchmark.personal_predictions(calibration, test, benchmark.INPUTS)
    test["rpe_6_20"] = [6, 20]
    after, _ = benchmark.personal_predictions(calibration, test, benchmark.INPUTS)
    for method in before:
        np.testing.assert_allclose(before[method], after[method])
