"""Output shifts and quantile losses must not alter genuine answers."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from test_blend_sensitivity import person

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location(
    "forced_upper_blends", SCRIPTS / "benchmark_forced_upper_blends.py"
)
benchmark = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(SCRIPTS))
try:
    spec.loader.exec_module(benchmark)
finally:
    sys.path.pop(0)


def test_shift_is_positive_bounded_and_rejects_invalid_scores():
    np.testing.assert_allclose(benchmark.shifted([2, 9.8], 1), [3, 10])
    for values, delta in [
        ([np.inf], 1),
        ([np.nan], 1),
        ([11], 1),
        ([2], -1),
        ([2], np.inf),
    ]:
        with pytest.raises(ValueError, match="finite bounded"):
            benchmark.shifted(values, delta)


def test_shifted_copy_blend_is_a_constant_correction_away_from_bounds():
    ordinary = np.array([2, 4, 6], float)
    changed = benchmark.shifted(ordinary, 1)
    np.testing.assert_allclose(0.25 * changed + 0.75 * ordinary, ordinary + 0.25)
    # Clipping the high component before blending changes the boundary case.
    assert 0.5 * benchmark.shifted([9.8], 1)[0] + 0.5 * 9.8 == pytest.approx(9.9)


def synthetic_context():
    return {
        "truth": np.full(4, 5.0),
        "weights": np.full(4, 0.25),
        "predictions": {
            benchmark.component_key("random_forest", {}): np.full(4, 4.0),
            benchmark.component_key("linear_svr", {}): np.full(4, 4.5),
            benchmark.quantile_key(0.8): np.full(4, 7.0),
        },
    }


def test_selection_requires_measured_upper_direction_and_preserves_truth():
    context = synthetic_context()
    truth_before = context["truth"].copy()
    selected = benchmark.select(context)
    assert selected["regular_under_candidates"] == 2
    for choice in selected["choices"].values():
        assert choice["upper_earlier_bias"] > 0
        assert choice["upper_earlier_over_fraction"] > 0.5
    assert selected["choices"]["shift_same_predictor"]["same_regular_predictor"]
    assert selected["baseline_mean_correction"] == pytest.approx(0.75)
    assert selected["baseline_median_correction"] == pytest.approx(0.75)
    np.testing.assert_array_equal(context["truth"], truth_before)


def test_upper_quantile_name_does_not_guarantee_empirical_overprediction():
    context = synthetic_context()
    context["predictions"][benchmark.quantile_key(0.8)] = np.full(4, 4.9)
    assert benchmark.select(context)["choices"]["quantile"] is None


def test_quantile_training_uses_real_targets_with_different_loss(monkeypatch):
    frame, columns = person()
    calls = []

    class Quantile:
        def __init__(self, **parameters):
            calls.append(parameters)

        def fit(self, x, y, sample_weight):
            np.testing.assert_array_equal(y, frame.target_native.iloc[:12])
            np.testing.assert_array_equal(sample_weight, np.ones(12))
            return self

        def predict(self, q):
            return np.full(len(q), 6.0)

    monkeypatch.setattr(benchmark, "GradientBoostingRegressor", Quantile)
    result = benchmark.quantile_forecasts(
        frame.iloc[:12], frame.iloc[12:], columns, [benchmark.quantile_key(0.8)]
    )
    assert calls[0]["loss"] == "quantile" and calls[0]["alpha"] == 0.8
    np.testing.assert_array_equal(next(iter(result.values())), np.full(6, 6.0))


def test_actual_quantile_model_is_finite_bounded_and_uses_earlier_data():
    frame, columns = person()
    result = benchmark.quantile_forecasts(
        frame.iloc[:12], frame.iloc[12:], columns, [benchmark.quantile_key(0.8)]
    )
    p = next(iter(result.values()))
    assert p.shape == (6,) and np.isfinite(p).all()
    assert ((p >= 0) & (p <= 10)).all()


def test_context_ignores_outer_answers():
    frame, _ = person()
    q = frame.iloc[12:16]
    trials = [
        {"family": name, "parameters": {}, "prediction": q.target_native.tolist()}
        for name in ("random_forest", "linear_svr")
    ]
    tuning = {
        "participant": "p",
        "validation_ids": q.sample_id.tolist(),
        "trials": trials,
    }
    before = benchmark.select(
        benchmark.context([tuning], frame.set_index("sample_id", drop=False))
    )
    changed = frame.copy()
    changed.loc[16:, "target_native"] = 0
    assert (
        benchmark.select(
            benchmark.context([tuning], changed.set_index("sample_id", drop=False))
        )
        == before
    )


def test_upper_fitting_obeys_the_common_cutoff(monkeypatch):
    frame, columns = person()
    cutoff = frame.session_order_start.iloc[14]
    folds = benchmark.inner_folds(frame.iloc[:14])
    tuning = {
        "participant": "p",
        "validation_ids": [sid for _, q in folds for sid in q.sample_id],
        "trials": [],
    }

    def earlier_forecasts(training, query, names, keys):
        assert training.report_order.max() < query.session_order_start.min() < cutoff
        return {key: np.full(len(query), training.target_native.mean()) for key in keys}

    monkeypatch.setattr(benchmark, "quantile_forecasts", earlier_forecasts)
    before = benchmark.tune_upper(frame, columns, cutoff, tuning)
    changed = frame.copy()
    changed.loc[14:, "target_native"] = 0
    assert benchmark.tune_upper(changed, columns, cutoff, tuning) == before
