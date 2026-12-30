"""Independent interval ranks, session weighting and serving calibration gates."""

import numpy as np
import pandas as pd
import pytest

from tacticaltrack.uncertainty import (
    calibration_from_saved_reports,
    interval_from_metadata,
    interval_from_scores,
    score_quantile,
)


def saved_reports():
    dates = pd.date_range("2025-01-01", periods=24, tz="UTC")
    return pd.DataFrame(
        dict(
            player_id="p",
            session_id=[f"s{i:02d}" for i in range(24)],
            window_id=np.arange(24),
            source="sensor",
            fatigue_0_10=5.0,
            pre_feedback_prediction=5.0 - np.arange(24) / 10,
            pre_feedback_model_version="earlier-model",
            session_completed_at=dates,
            label_available_at=dates,
        )
    )


def test_finite_sample_rank_matches_independent_order_statistic():
    scores = np.arange(20) / 10
    state = score_quantile(scores)
    assert state["rank"] == 19 and state["radius_0_10"] == 1.8
    assert state["available"] and not state["coverage_guaranteed"]
    interval = interval_from_scores(9.5, scores)
    assert interval["lower_0_10"] == pytest.approx(7.7)
    assert interval["upper_0_10"] == 10
    assert not score_quantile(scores[:19])["available"]
    assert not score_quantile(scores, coverage=0.99)["available"]
    expanded = interval_from_scores(5, scores, lower=3, upper=7)
    assert expanded["lower_0_10"] == 1.2 and expanded["upper_0_10"] == 8.8


@pytest.mark.parametrize("bad", [[np.inf], [np.nan], [-1], [11], [[1, 2]]])
def test_invalid_calibration_scores_cannot_be_clipped_into_valid_intervals(bad):
    with pytest.raises(ValueError):
        score_quantile(bad)


def test_sessions_have_equal_influence_and_future_answers_are_excluded():
    frame = saved_reports()
    before = "2025-01-23T12:00:00+00:00"
    state = calibration_from_saved_reports(frame, before=before)
    assert state["calibration_sessions"] == 23
    assert state["source_session_ids"] == [f"s{i:02d}" for i in range(23)]
    assert state["radius_0_10"] == pytest.approx(2.1)
    copies = pd.concat([frame.iloc[[1]]] * 100, ignore_index=True)
    copies["window_id"] = np.arange(100, 200)
    repeated = calibration_from_saved_reports(pd.concat([frame, copies]), before=before)
    assert repeated["radius_0_10"] == state["radius_0_10"]
    assert repeated["calibration_sessions"] == state["calibration_sessions"]
    # A late genuine answer makes the whole scored session unavailable until it arrives.
    late = frame.iloc[[2]].copy()
    late["window_id"] = 500
    late["label_available_at"] = pd.Timestamp("2026-01-01", tz="UTC")
    state = calibration_from_saved_reports(pd.concat([frame, late]), before=before)
    assert "s02" not in state["source_session_ids"]


def test_missing_forecasts_stay_missing_and_demo_or_mixed_players_are_rejected():
    frame = saved_reports()
    frame["pre_feedback_prediction"] = np.nan
    state = calibration_from_saved_reports(frame)
    assert not state["available"] and state["calibration_sessions"] == 0
    assert state["reports_without_saved_forecasts"] == 24
    for name, value in (("source", "demonstration"), ("player_id", "someone_else")):
        frame = saved_reports()
        frame.loc[0, name] = value
        with pytest.raises(ValueError):
            calibration_from_saved_reports(frame)


def test_metadata_serves_advisory_ranges_without_altering_point_score():
    state = calibration_from_saved_reports(saved_reports())
    result = interval_from_metadata(5.0, state)
    assert result["available"] and not result["coverage_guaranteed"]
    assert result["lower_0_10"] == pytest.approx(5 - state["radius_0_10"])
    assert not interval_from_metadata(
        5.0, state, diagnostic_flags=["outside_training_range"]
    )["available"]
    assert not interval_from_metadata(5.0, None)["available"]
    assert (
        interval_from_metadata(5.0, state, player_id="different")["reason"]
        == "interval_player_mismatch"
    )
    for key, value in (
        ("radius_0_10", np.inf),
        ("rank", 1),
        ("calibration_sessions", 0.5),
        ("method", "unknown"),
        ("target", "whole_session_exertion"),
    ):
        result = interval_from_metadata(5.0, {**state, key: value})
        assert (
            not result["available"]
            and result["reason"] == "invalid_saved_interval_calibration"
        )
    missing = dict(state)
    missing.pop("method")
    assert not interval_from_metadata(5.0, missing)["available"]


def test_existing_prediction_endpoint_exposes_optional_interval_only():
    from tacticaltrack.fatigue_models import RandomForestSVRBlend
    from tacticaltrack.regression import predict_report, predict_report_with_reliability

    x = pd.DataFrame({"speed": np.arange(30) / 10})
    model = RandomForestSVRBlend().fit(x, np.full(30, 5.0))
    artifact = {
        "model": model,
        "metadata": {
            "feature_names": ["speed"],
            "training_feature_ranges": {"speed": {"min": 0.0, "max": 2.9}},
            "prediction_interval_calibration": calibration_from_saved_reports(
                saved_reports()
            ),
        },
    }
    point, details = predict_report_with_reliability(artifact, {"speed": 1.0})
    assert point == predict_report(artifact, {"speed": 1.0})
    assert details["prediction_interval"]["available"]
    assert details["calibrated_confidence"] is False
    _, outside = predict_report_with_reliability(artifact, {"speed": 30.0})
    assert not outside["prediction_interval"]["available"]


def test_model_activation_persists_only_saved_forecast_calibration(tmp_path):
    from test_continuous_personal_learning import feedback_session
    from test_personal_learning import add_session, url

    from tacticaltrack.ai_store import AIStore
    from tacticaltrack.personal_learning import PersonalLearner

    store = AIStore(url(tmp_path / "temporary.sqlite3"))
    learner = PersonalLearner(store, tmp_path / "models")
    try:
        for i in range(4):
            add_session(store, "7", f"s{i}")
        result = learner.train_player("7")
        assert result["status"] == "activated"
        metadata = learner.active_artifact("7")["metadata"]
        assert not metadata["prediction_interval_calibration"]["available"]
        feedback_session(store, learner)
        assert learner.train_player("7")["status"] == "activated"
        calibration = learner.active_artifact("7")["metadata"][
            "prediction_interval_calibration"
        ]
        assert calibration["calibration_sessions"] == 1
        assert calibration["source_session_ids"] == ["feedback"]
        assert len(calibration["source_window_ids"]) == 6
        assert not calibration["available"]
        assert calibration["reports_without_saved_forecasts"] == 24
    finally:
        learner.close()
        store.close()
