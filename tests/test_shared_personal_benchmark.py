"""Leakage and weighting tests for known-person shared/personal comparison."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_shared_personal import before, correct, donors_before, fit_modes
from sklearn.linear_model import Ridge

SPEC = {
    "native_scale_name": "fixture",
    "native_min": 0,
    "native_max": 10,
    "higher_native_means_more_fatigue": True,
}


def sample():
    return pd.DataFrame(
        {
            "sample_id": [
                "own",
                "past",
                "same_date",
                "future",
                "other_outer",
                "other_track",
            ],
            "participant_id": ["a", "b", "b", "b", "c", "b"],
            "track_id": ["x", "x", "x", "x", "x", "y"],
            "split": ["train", "train", "train", "train", "test", "train"],
            "session_order_start": [
                "2020-01-01",
                "2020-01-01",
                "2020-01-03",
                "2020-01-04",
                "2020-01-01",
                "2020-01-01",
            ],
            "session_order_end": [
                "2020-01-01",
                "2020-01-01",
                "2020-01-03",
                "2020-01-04",
                "2020-01-01",
                "2020-01-01",
            ],
            "report_order": [
                "2020-01-01",
                "2020-01-01",
                "2020-01-03",
                "2020-01-04",
                "2020-01-01",
                "2020-01-01",
            ],
        }
    )


def test_donors_exclude_target_other_track_all_outer_rows_and_same_or_future_dates():
    result = donors_before(sample(), "x", "a", "2020-01-03")
    assert result.sample_id.tolist() == ["past"]


def test_answer_availability_must_precede_cutoff_even_if_session_earlier():
    data = sample()
    data.loc[data.sample_id.eq("past"), "report_order"] = "2020-01-04"
    assert not before(data, "2020-01-03")[1]


def calibration():
    return pd.DataFrame(
        {
            "x": [0.0, 1.0, 2.0],
            "target_native": [2.0, 3.0, 4.0],
            "session_weight": [0.5, 0.5, 1.0],
            "session_id": ["one", "one", "two"],
            "sample_id": ["a", "b", "c"],
        }
    )


def test_personal_bias_shrinkage_uses_independent_session_count():
    cal = calibration()
    query = cal.iloc[:1].copy()
    base = np.array([1.0, 1.0, 1.0])
    p = np.array([2.0])
    expected = 2 + np.average(
        cal.target_native - base, weights=cal.session_weight
    ) * 2 / (2 + 10)
    np.testing.assert_allclose(
        correct(base, p, cal, query, ["x"], SPEC, "shared_personal_bias", 10),
        [expected],
    )


def test_query_answers_cannot_change_any_training_strategy():
    cal = calibration()
    donor = cal.copy()
    donor["target_native"] = [1.0, 4.0, 7.0]
    query = cal.copy()
    a, _ = fit_modes(Ridge(alpha=4), cal, query, donor, ["x"], SPEC)
    query["target_native"] = [999.0, np.nan, -999.0]
    b, _ = fit_modes(Ridge(alpha=4), cal, query, donor, ["x"], SPEC)
    assert a.keys() == b.keys()
    for mode in a:
        for (ka, pa), (kb, pb) in zip(a[mode], b[mode], strict=True):
            assert ka == kb
            np.testing.assert_array_equal(pa, pb)


def test_personal_ridge_corrects_reversed_daily_scale_in_severity_direction():
    spec = {
        **SPEC,
        "native_min": 1,
        "native_max": 5,
        "higher_native_means_more_fatigue": False,
    }
    cal = calibration()
    cal["target_native"] = [4.0, 4.0, 4.0]
    p = correct(
        np.array([2.0, 2.0, 2.0]),
        np.array([2.0]),
        cal,
        cal.iloc[:1],
        ["x"],
        spec,
        "shared_personal_ridge",
        4,
    )
    np.testing.assert_allclose(p, [4.0], atol=1e-10)


def test_continuous_replay_predicts_before_revealing_each_complete_session(
    tmp_path, monkeypatch
):
    import json

    import replay_long_history as replay
    from sklearn.dummy import DummyRegressor

    rows = []
    for person in ["a", "b"]:
        for day in range(1, 5):
            rows.append(
                dict(
                    participant_id=person,
                    track_id="fixture",
                    sample_id=f"{person}{day}",
                    session_id=f"{person}-day{day}",
                    session_order_start=f"2020-01-0{day}",
                    session_order_end=f"2020-01-0{day}",
                    report_order=f"2020-01-0{day}",
                    split="train" if day < 3 else "test",
                    benchmark_eligible=True,
                    x=float(day),
                    target_native=float(day),
                    session_weight=1.0,
                )
            )
    data = pd.DataFrame(rows)
    monkeypatch.setattr(replay, "OUT", tmp_path)
    monkeypatch.setattr(
        replay,
        "registry",
        lambda: {
            "candidate": [Ridge(alpha=4)],
            "random_forest_current": [Ridge(alpha=4)],
            "mean": [DummyRegressor()],
        },
    )
    original = replay.fit_modes

    def guarded(template, cal, query, donors, columns, spec, requested=None):
        assert query.target_native.isna().all()
        assert cal.session_order_end.max() < query.session_order_start.min()
        assert donors.participant_id.ne("a").all() and donors.split.eq("train").all()
        return original(
            template, cal, query, donors, columns, spec, requested=requested
        )

    monkeypatch.setattr(replay, "fit_modes", guarded)
    plan = dict(
        track="fixture",
        profile="motion",
        mode="personal",
        family="candidate",
        config_by_person={"a": dict(config=0, parameter=None)},
    )
    spec = {**SPEC, "feature_profiles": {"motion": ["x"]}}
    replay.replay_person(
        plan, data.loc[data.participant_id.eq("a")], data, spec, "first"
    )
    path = tmp_path / "continuous-checkpoints/fixture/motion/a.json"
    a = json.loads(path.read_text())
    data.loc[data.sample_id.eq("a3"), "target_native"] = 9.0
    replay.replay_person(
        plan, data.loc[data.participant_id.eq("a")], data, spec, "changed-answer"
    )
    b = json.loads(path.read_text())
    pa = {
        (r["method"], r["sample_id"]): r["prediction_native"] for r in a["predictions"]
    }
    pb = {
        (r["method"], r["sample_id"]): r["prediction_native"] for r in b["predictions"]
    }
    for method in ["earlier_inner_selected", "personal_current_rf", "personal_mean"]:
        assert pa[(method, "a3")] == pb[(method, "a3")]
    assert pa[("personal_mean", "a4")] != pb[("personal_mean", "a4")]
