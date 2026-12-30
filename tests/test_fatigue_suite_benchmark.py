"""Guard benchmark boundaries and clinically relevant scale direction."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_fatigue_suite import native, predict, prepare
from sklearn.linear_model import Ridge

SPEC = {
    "native_scale_name": "test freshness 1–5",
    "native_min": 1,
    "native_max": 5,
    "higher_native_means_more_fatigue": False,
}


def frame():
    return pd.DataFrame(
        {
            "x": [1.0, np.nan, 3.0],
            "absent": [np.nan] * 3,
            "session_weight": [0.5, 0.5, 1.0],
            "target_native": [1.0, 2.0, 4.0],
            "sample_id": ["a", "b", "c"],
            "session_id": ["v1", "v1", "v2"],
        }
    )


def test_imputation_ignores_query_and_drops_training_empty_columns():
    train = frame()
    q = pd.DataFrame({"x": [100000.0, np.nan], "absent": [9.0, 10.0]})
    x, t, a = prepare(train, q, ["x", "absent"])
    assert a["features"] == ["x"]
    assert a["medians"] == [3.0]
    assert a["train_ids"] == ["a", "b", "c"]
    assert np.isfinite(t).all()
    _, _, b = prepare(
        train, pd.DataFrame({"x": [-999999.0], "absent": [0.0]}), ["x", "absent"]
    )
    assert a == b


def test_predictions_cannot_depend_on_query_targets():
    train = frame()
    query = train.copy()
    p, _ = predict(Ridge(alpha=4), train, query, ["x"], SPEC)
    query["target_native"] = [999, -999, np.nan]
    p2, _ = predict(Ridge(alpha=4), train, query, ["x"], SPEC)
    np.testing.assert_array_equal(p, p2)


def test_reverse_native_conversion_and_nonfinite_rejection():
    np.testing.assert_equal(native([0, 10, -1, 11], SPEC), [5, 1, 5, 1])
    with pytest.raises(ValueError, match="Nonfinite"):
        native([np.nan], SPEC)


def test_constant_history_policy_is_explicit():
    train = frame()
    train["target_native"] = 2.0
    p, a = predict(Ridge(), train, train, ["x"], SPEC)
    np.testing.assert_allclose(p, 2)
    assert a["fallback"] == "one_or_constant_training_label"


def test_outer_labels_never_select_family_configuration():
    from benchmark_fatigue_suite import evaluate_person

    data = pd.DataFrame(
        {
            "x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "target_native": [1.0, 2.0, 3.0, 4.0, 5.0, 4.0],
            "session_weight": [0.5] * 6,
            "sample_id": list("abcdef"),
            "session_id": ["one", "one", "two", "two", "three", "three"],
            "participant_id": ["same-person"] * 6,
            "track_id": ["one-instrument"] * 6,
            "split": ["train"] * 4 + ["test"] * 2,
            "inner_split": ["train"] * 2
            + ["validation"] * 2
            + ["outer_test_do_not_tune"] * 2,
            "session_start_utc": ["2020-01-01"] * 2
            + ["2020-01-02"] * 2
            + ["2020-01-03"] * 2,
            "session_end_utc": ["2020-01-01T01:00"] * 2
            + ["2020-01-02T01:00"] * 2
            + ["2020-01-03T01:00"] * 2,
            "report_time_utc": [str(i) for i in range(6)],
        }
    )
    models = {"ridge": [Ridge(alpha=0.1), Ridge(alpha=40)]}
    first = evaluate_person(data, SPEC, ["x"], models)
    data.loc[data.split.eq("test"), "target_native"] = np.nan
    second = evaluate_person(data, SPEC, ["x"], models)
    assert first["ridge"]["chosen_config"] == second["ridge"]["chosen_config"]
    np.testing.assert_array_equal(
        first["ridge"]["prediction_native"], second["ridge"]["prediction_native"]
    )


def test_bayesian_no_intercept_keeps_weighted_target_mean():
    from sklearn.linear_model import BayesianRidge

    train = frame()
    train["target_native"] = [2.0, 3.0, 4.0]
    spec = {
        "native_scale_name": "fixture",
        "native_min": 0,
        "native_max": 10,
        "higher_native_means_more_fatigue": True,
    }
    p, _ = predict(BayesianRidge(fit_intercept=False), train, train, ["x"], spec)
    # A linear fit on weighted-centered X must retain the weighted target intercept.
    np.testing.assert_allclose(
        np.average(p, weights=train.session_weight),
        np.average(train.target_native, weights=train.session_weight),
        atol=1e-10,
    )
