"""Chronology, meaningful damping and frozen-policy experiment controls."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tacticaltrack.fatigue_models import RandomForestSVRBlend

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location(
    "blend_sensitivity", SCRIPTS / "benchmark_blend_sensitivity.py"
)
benchmark = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(SCRIPTS))
try:
    spec.loader.exec_module(benchmark)
finally:
    sys.path.pop(0)


def person():
    rng = np.random.default_rng(42)
    columns = [f"soc_{c}" for group in benchmark.GROUPS.values() for c in group]
    frame = pd.DataFrame(rng.uniform(1, 10, (18, len(columns))), columns=columns)
    dates = pd.date_range("2020-01-01", periods=len(frame), tz="UTC")
    frame = frame.assign(
        participant_id="p",
        sample_id=[f"w{i}" for i in range(len(frame))],
        session_id=[f"s{i}" for i in range(len(frame))],
        session_order_start=dates,
        session_order_end=dates,
        report_order=dates,
        split=["train"] * 16 + ["test"] * 2,
        target_native=np.linspace(1, 9, len(frame)),
    )
    return frame, columns


def test_damping_changes_svr_representation_after_scaling_only():
    frame, columns = person()
    profile = {"columns": columns, "damp": {columns[0]: 0.25}}
    z, q, dz, dq = benchmark.standardized(frame.iloc[:12], frame.iloc[12:], profile)
    np.testing.assert_allclose(dz[:, 0], z[:, 0] * 0.25)
    np.testing.assert_allclose(dq[:, 0], q[:, 0] * 0.25)
    np.testing.assert_array_equal(dz[:, 1:], z[:, 1:])
    np.testing.assert_allclose(np.average(z, axis=0), 0, atol=1e-12)
    profile["damp"][columns[0]] = 0
    with pytest.raises(ValueError, match="Damping"):
        benchmark.standardized(frame.iloc[:12], frame.iloc[12:], profile)


def test_default_components_match_serving_estimator_with_unequal_session_sizes():
    frame, columns = person()
    training, query = frame.iloc[:14].copy(), frame.iloc[14:]
    # Two windows share one session; its total influence remains one.
    training.loc[1, "session_id"] = "s0"
    w = benchmark.weights(training)
    assert w[0] == w[1] == 0.5
    model = RandomForestSVRBlend().fit(
        training[columns], training.target_native, sample_weight=w
    )
    parts = benchmark.fold_components(
        [(training, query)],
        {"columns": columns, "damp": {}},
        [benchmark.DEFAULT_RF],
        [benchmark.DEFAULT_SVR],
        {},
    )
    np.testing.assert_allclose(
        0.5 * parts["rf"][benchmark.DEFAULT_RF]
        + 0.5 * parts["svr"][benchmark.DEFAULT_SVR],
        model.predict(query[columns]),
        atol=1e-12,
        rtol=0,
    )


def test_future_answers_and_split_sessions_are_rejected():
    frame, _ = person()
    benchmark.validate_person(frame)
    training, query = frame.iloc[:12].copy(), frame.iloc[12:]
    training.loc[0, "report_order"] = query.session_order_start.min()
    with pytest.raises(ValueError, match="cutoff"):
        benchmark.assert_earlier(training, query)
    frame.loc[16, "session_id"] = frame.loc[0, "session_id"]
    with pytest.raises(ValueError, match="crossing"):
        benchmark.validate_person(frame)


def test_inner_folds_reject_outer_rows_and_filter_delayed_answers():
    frame, _ = person()
    with pytest.raises(ValueError, match="initial training"):
        benchmark.inner_folds(frame)
    history = frame.iloc[:16].copy()
    history.loc[0, "report_order"] = frame.session_order_start.iloc[-1]
    folds = benchmark.inner_folds(history)
    assert len(folds) == 3
    for training, query in folds:
        benchmark.assert_earlier(training, query)
        assert "w0" not in set(training.sample_id)
        assert query.split.eq("train").all()


def test_profiles_remove_features_or_keep_them_for_damping():
    _, columns = person()
    profiles = benchmark.make_profiles(columns)
    assert len(columns) == 26
    assert len(profiles) == 99
    assert columns[0] not in profiles[f"drop:{columns[0]}"]["columns"]
    assert profiles[f"damp:{columns[0]}:0.25"]["columns"] == columns
    assert len(profiles["compact"]["columns"]) == 8
    assert len(profiles["workload"]["columns"]) == 5


def test_global_trials_give_people_equal_influence_and_require_common_coverage():
    base = benchmark.recipe()
    results = [
        {"trials": [{**base, "mae": 1, "mse": 1}]},
        {"trials": [{**base, "mae": 3, "mse": 9}]},
    ]
    score = benchmark.aggregate_trials(results)[0]
    assert score["mae"] == 2 and score["mse"] == 5
    results[0]["trials"].append(
        {**benchmark.recipe(rf_weight=0.25), "mae": 0, "mse": 0}
    )
    with pytest.raises(ValueError, match="every person"):
        benchmark.aggregate_trials(results)


def test_replay_predicts_before_revealing_answers(monkeypatch):
    frame, columns = person()
    profile = {"all": {"columns": columns, "damp": {}}}
    plans = {"fixed": benchmark.recipe()}
    monkeypatch.setattr(
        benchmark,
        "fit_component",
        lambda kind, config, z, q, y, w: np.full(len(q), np.average(y, weights=w)),
    )
    original = benchmark.replay_person(frame, profile, plans)
    changed = frame.copy()
    changed.loc[16, "target_native"] = 0
    repeated = benchmark.replay_person(changed, profile, plans)
    before = [
        r["prediction_native"] for r in original["forecasts"] if r["policy"] == "fixed"
    ]
    after = [
        r["prediction_native"] for r in repeated["forecasts"] if r["policy"] == "fixed"
    ]
    assert before[0] == after[0]
    assert before[1] != after[1]
    assert original["audit"][0]["training_ids"] == frame.sample_id.iloc[:16].tolist()
    assert original["audit"][1]["training_ids"] == frame.sample_id.iloc[:17].tolist()


def test_selection_only_returns_recipes_from_earlier_trials():
    base = {**benchmark.recipe(), "mae": 1.0, "mse": 1.5}
    better = {**benchmark.recipe(svr=(0.3, 0.2)), "mae": 0.8, "mse": 1.0}
    screens = [{"participant": "p", "trials": [base]}]
    tuned = [{"participant": "p", "trials": [base, better]}]
    choices = benchmark.select_policies(screens, tuned)["p"]
    assert choices["epsilon_only"]["svr"] == [0.3, 0.2]
    assert choices["baseline_50_50"] == benchmark.recipe()
    assert choices["rf_tuned"] == benchmark.recipe()


def test_independent_report_metrics_balance_sessions_and_people():
    report_spec = importlib.util.spec_from_file_location(
        "sensitivity_report", SCRIPTS / "report_blend_sensitivity.py"
    )
    report = importlib.util.module_from_spec(report_spec)
    report_spec.loader.exec_module(report)
    frame = pd.DataFrame(
        {
            "participant_id": ["a", "a", "a", "b"],
            "session_id": ["s1", "s1", "s2", "s1"],
            "sample_id": ["w1", "w2", "w3", "w4"],
            "target_native": [2, 2, 8, 4],
        }
    )
    score = report.independent_metrics(frame, [4, 2, 6, 4])
    assert score["mae_scale_points_0_10"] == 0.75
    assert score["rmse_scale_points_0_10"] == pytest.approx(np.sqrt(1.5))
    assert score["bias_scale_points_0_10"] == -0.25
    assert score["within_one_scale_point_fraction"] == 0.625
    assert score["high_report_underestimated_over_one_scale_point_fraction"] == 1
    with pytest.raises(ValueError, match="bounded"):
        report.independent_metrics(frame, [np.inf, 2, 6, 4])


def test_global_selection_ignores_outer_answers_and_later_training_answers(monkeypatch):
    frame, columns = person()
    profiles = {"all": {"columns": columns, "damp": {}}}
    cutoff = frame.session_order_start.iloc[14]

    def earlier_only_components(folds, profile, forests, svrs, cache):
        prediction = np.concatenate(
            [
                np.full(len(query), training.target_native.mean())
                for training, query in folds
            ]
        )
        return {
            "rf": {tuple(config): prediction for config in forests},
            "svr": {tuple(config): prediction for config in svrs},
        }

    monkeypatch.setattr(benchmark, "fold_components", earlier_only_components)
    before = benchmark.screen_person(frame, profiles, cutoff)
    changed = frame.copy()
    # These include this player's still-training rows that occur after another
    # player's first test, as well as this player's own outer outcomes.
    changed.loc[14:, "target_native"] = 0
    after = benchmark.screen_person(changed, profiles, cutoff)
    assert before == after
    assert all(
        set(fold["training_ids"] + fold["validation_ids"]).issubset(
            frame.sample_id.iloc[:14]
        )
        for fold in after["folds"]
    )
