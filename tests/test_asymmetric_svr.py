"""Independent gradient/native-solver oracles for the internal loss change."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.svm import LinearSVR
from test_blend_sensitivity import person
from test_rf_svr_blend import values

from tacticaltrack.fatigue_models import SessionScaler

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location(
    "asymmetric_svr", SCRIPTS / "benchmark_asymmetric_svr.py"
)
benchmark = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(SCRIPTS))
try:
    spec.loader.exec_module(benchmark)
finally:
    sys.path.pop(0)


def test_objective_gradient_matches_central_differences():
    rng = np.random.default_rng(82)
    design = np.column_stack([rng.normal(size=(17, 3)), np.ones(17)])
    y, w, theta = rng.uniform(1, 9, 17), rng.uniform(0.1, 1, 17), rng.normal(size=4)
    loss, gradient = benchmark.objective(theta, design, y, w, 0.3, 0.05, 9)
    numerical = []
    for i in range(len(theta)):
        delta = np.zeros(len(theta))
        delta[i] = 1e-6
        plus = benchmark.objective(theta + delta, design, y, w, 0.3, 0.05, 9)[0]
        minus = benchmark.objective(theta - delta, design, y, w, 0.3, 0.05, 9)[0]
        numerical.append((plus - minus) / 2e-6)
    assert np.isfinite(loss)
    np.testing.assert_allclose(gradient, numerical, atol=1e-6, rtol=1e-6)


def test_equal_cost_reproduces_native_linear_svr_with_session_weights():
    x, y, w = values()
    scaler = SessionScaler().fit(x, sample_weight=w)
    z = scaler.transform(x)
    modified = benchmark.AsymmetricLinearSVR().fit(z, y, sample_weight=w)
    native = LinearSVR(
        C=0.3,
        epsilon=0.05,
        loss="squared_epsilon_insensitive",
        dual=False,
        tol=1e-10,
        max_iter=100000,
        random_state=42,
    ).fit(z, y, sample_weight=w)
    np.testing.assert_allclose(
        modified.predict(z), native.predict(z), atol=1e-5, rtol=0
    )
    np.testing.assert_allclose(modified.coef_, native.coef_, atol=1e-5, rtol=0)
    assert modified.intercept_ == pytest.approx(native.intercept_[0], abs=1e-5)


def test_higher_under_cost_learns_different_slopes_without_changing_targets():
    rng = np.random.default_rng(23)
    x = np.linspace(-2, 2, 40).reshape(-1, 1)
    y = np.clip(
        4 + 0.7 * x[:, 0] + np.where(x[:, 0] > 0, 2, 0) + rng.normal(0, 0.2, 40), 0, 10
    )
    original_y = y.copy()
    ordinary = benchmark.AsymmetricLinearSVR(under_ratio=1).fit(x, y)
    upper = benchmark.AsymmetricLinearSVR(under_ratio=9).fit(x, y)
    difference = upper.predict(x) - ordinary.predict(x)
    assert difference.mean() > 0
    assert np.ptp(difference) > 0.01  # The change is not a fixed score offset.
    assert not np.allclose(upper.coef_, ordinary.coef_)
    np.testing.assert_array_equal(y, original_y)


def test_failed_refit_retains_working_fitted_state(monkeypatch):
    x, y, w = values()
    model = benchmark.AsymmetricLinearSVR().fit(x, y, sample_weight=w)
    before = model.predict(x)
    monkeypatch.setattr(
        benchmark,
        "minimize",
        lambda *a, **k: SimpleNamespace(success=False, message="fixture failure"),
    )
    with pytest.raises(ValueError, match="optimizer failed"):
        model.fit(x, y, sample_weight=w)
    np.testing.assert_array_equal(model.predict(x), before)


@pytest.mark.parametrize(
    "kwargs", [{"under_ratio": 0}, {"under_ratio": np.inf}, {"C": 0}, {"epsilon": -1}]
)
def test_invalid_loss_settings_rejected(kwargs):
    x, y, _ = values()
    with pytest.raises(ValueError, match="configuration"):
        benchmark.AsymmetricLinearSVR(**kwargs).fit(x, y)


def test_nonfinite_targets_and_invalid_weights_rejected():
    x, y, w = values()
    bad_y = y.copy()
    bad_y[0] = np.nan
    with pytest.raises(ValueError, match="genuine"):
        benchmark.AsymmetricLinearSVR().fit(x, bad_y)
    with pytest.raises(ValueError, match="weights"):
        benchmark.AsymmetricLinearSVR().fit(x, y, sample_weight=w * 0)


def test_ratio_name_is_not_enough_to_qualify_as_an_overpredictor():
    context = {
        "truth": np.full(4, 5.0),
        "weights": np.full(4, 0.25),
        "ordinary": {
            json.dumps([family, {}]): np.full(4, 4.0)
            for family in ("random_forest", "linear_svr")
        },
        "modified": {
            "1.0": np.full(4, 4.0),
            "2.0": np.full(4, 6.0),
            "16.0": np.array([10, 4, 4, 4]),
        },
    }
    selected = benchmark.select(context)
    assert selected["choices"]["pair"]["ratio"] == "2.0"
    assert all(t["ratio"] != "16.0" for t in selected["pair_trials"])
    assert selected["choices"]["same_svr_pair"]["mae"] == 0


def test_internal_fitting_never_reads_later_answers(monkeypatch):
    frame, columns = person()
    cutoff = frame.session_order_start.iloc[14]
    folds = benchmark.inner_folds(frame.iloc[:14])
    old = {
        "participant": "p",
        "validation_ids": [sid for _, q in folds for sid in q.sample_id],
        "folds": [],
        "trials": [],
    }

    def causal_forecasts(training, query, names, ratios=benchmark.RATIOS):
        assert training.report_order.max() < query.session_order_start.min() < cutoff
        return {
            str(r): np.full(len(query), training.target_native.mean()) for r in ratios
        }, {}

    monkeypatch.setattr(benchmark, "asym_forecasts", causal_forecasts)
    before = benchmark.tune(frame, columns, cutoff, old)
    changed = frame.copy()
    changed.loc[14:, "target_native"] = 0
    assert benchmark.tune(changed, columns, cutoff, old) == before
