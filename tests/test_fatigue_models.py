"""Numerical learning checks; generated fixtures never enter project data."""

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update

from tacticaltrack.ai_store import AIStore
from tacticaltrack.api import create_app
from tacticaltrack.coaching import TrackSample
from tacticaltrack.fatigue_models import (
    FatigueRegressor,
    algorithms,
    known_before,
    metrics,
    select_candidate,
    session_weights,
    validate_public_artifact,
)
from tacticaltrack.hardware import fatigue_history_features, motion_features
from tacticaltrack.personal_learning import PersonalLearner
from tacticaltrack.regression import explain_report, predict_report


def records(player, count=4, offset=0):
    rows = []
    for session in range(count):
        for i in range(8):
            speed = 0.5 + i * 0.6
            rows.append(
                {
                    **motion_features(np.arange(31), np.full(31, speed)),
                    "player_id": player,
                    "session_id": f"s-{session}",
                    "fatigue_0_10": min(10, speed * 1.4 + offset),
                    "session_started_at": f"2026-01-{session + 10:02d}T10:00:00+00:00",
                    "session_completed_at": f"2026-01-{session + 10:02d}T11:00:00+00:00",
                    "label_available_at": f"2026-01-{session + 10:02d}T10:30:00+00:00",
                }
            )
    return pd.DataFrame(rows)


def public_fixture():
    from sklearn.dummy import DummyRegressor

    names = ["mean_speed_mps"]
    model = DummyRegressor(strategy="constant", constant=9).fit(
        pd.DataFrame({"mean_speed_mps": [0.0, 5.0]}), [9.0, 9.0]
    )
    return {
        "model": model,
        "metadata": {
            "task": "session_exertion",
            "target": "session_rpe_0_10",
            "hardware_feature_version": 2,
            "beats_mean_baseline": True,
            "feature_names": names,
            "trained_at_utc": "2020-01-01T00:00:00+00:00",
            "provenance": {"source": "temporary test fixture"},
        },
    }


@pytest.mark.parametrize("algorithm", algorithms())
def test_shared_model_learns_player_correction_and_round_trips(tmp_path, algorithm):
    donors = records("donor", offset=0)
    target = records("target", offset=2)
    columns = ["mean_speed_mps", "distance_from_speed_m"]
    model = FatigueRegressor(algorithm, shared=True).fit(
        target[columns], target.fatigue_0_10, groups=target, donors=donors
    )
    base, correction = model.components(target[columns])
    assert np.mean(abs(model.predict(target[columns]) - target.fatigue_0_10)) < np.mean(
        abs(base - target.fatigue_0_10)
    )
    # Ridge deliberately shrinks the player's offset. With centered predictors,
    # its weighted mean is determined analytically by alpha, not by whether a
    # particular base algorithm happens to over/underestimate these fixtures.
    weights = session_weights(target)
    expected_offset = (
        np.average(target.fatigue_0_10 - base, weights=weights)
        * weights.sum()
        / (weights.sum() + 4.0)
    )
    assert expected_offset > 0
    assert np.average(correction, weights=weights) == pytest.approx(expected_offset)
    artifact = {"model": model, "metadata": {"feature_names": columns}}
    path = tmp_path / "personal.joblib"
    joblib.dump(artifact, path)
    loaded = joblib.load(path)
    features = target.iloc[0].to_dict()
    explained = explain_report(loaded, features)
    assert explained["prediction_0_10"] == pytest.approx(
        predict_report(loaded, features)
    )
    assert explained["public_response_is_current_fatigue"] is False
    assert not set(model.feature_names_in_) & {
        "player_id",
        "fatigue_0_10",
        "session_id",
    }


def test_public_transfer_is_a_feature_not_a_fatigue_label():
    local = records("7")
    columns = ["mean_speed_mps", "distance_from_speed_m"]
    model = FatigueRegressor(public_artifact=public_fixture()).fit(
        local[columns], local.fatigue_0_10, groups=local
    )
    prediction = model.predict(local[columns])
    assert prediction[0] < 2  # Frozen public response is 9, not the target.
    assert prediction[-1] > prediction[0] + 3
    assert model.explain(local[columns].iloc[:1])["public_transfer_used"]
    with pytest.raises(ValueError, match="public transfer"):
        model.predict(local[["distance_from_speed_m"]])


def test_shared_base_refuses_the_target_players_own_records():
    local = records("7")
    with pytest.raises(ValueError, match="excluded"):
        FatigueRegressor(shared=True).fit(
            local[["mean_speed_mps"]], local.fatigue_0_10, groups=local, donors=local
        )


@pytest.mark.skipif(
    "catboost" not in algorithms(), reason="Optional personal extra not installed"
)
def test_unusable_catboost_candidate_does_not_break_random_forest_fallback():
    local = records("7").iloc[:24].copy()
    for column, value in motion_features(np.arange(31), np.ones(31)).items():
        local[column] = value
    spec, report = select_candidate(local, pd.DataFrame())
    assert spec[0] == "random_forest"
    assert any(
        r["candidate"].startswith("catboost/") and r["status"] == "unavailable"
        for r in report["candidate_results"]
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("task", "window_fatigue"),
        ("target", "fatigue_0_10"),
        ("hardware_feature_version", 99),
        ("data_origin", "demonstration"),
        ("beats_mean_baseline", False),
    ],
)
def test_incompatible_public_targets_are_rejected(key, value):
    artifact = public_fixture()
    artifact["metadata"][key] = value
    with pytest.raises(ValueError, match="session-exertion"):
        validate_public_artifact(artifact)


def test_selection_excludes_late_donor_labels_and_holds_out_whole_inner_session(
    monkeypatch,
):
    import tacticaltrack.fatigue_models as module

    monkeypatch.setattr(module, "algorithms", lambda: ["random_forest"])
    local = records("7")
    donors = records("8")
    donors["session_started_at"] = "2025-01-01T00:00:00+00:00"
    donors["session_completed_at"] = "2025-01-01T02:00:00+00:00"
    donors["label_available_at"] = "2027-01-01T00:00:00+00:00"
    spec, report = select_candidate(local.iloc[:24], donors)
    assert not report["shared_candidates_available"]
    assert report["inner_training_session_ids"] == ["s-0", "s-1"]
    assert report["inner_validation_session_ids"] == ["s-2"]
    assert "s-3" not in str(report)
    assert not spec[1]
    assert known_before(donors, "2026-01-01T00:00:00+00:00").empty


def test_future_public_artifact_does_not_enter_historical_selection(monkeypatch):
    import tacticaltrack.fatigue_models as module

    monkeypatch.setattr(module, "algorithms", lambda: ["random_forest"])
    artifact = public_fixture()
    artifact["metadata"]["trained_at_utc"] = "2027-01-01T00:00:00+00:00"
    selected, report = select_candidate(
        records("7").iloc[:24], pd.DataFrame(), artifact
    )
    assert not selected[2]
    assert not report["public_transfer_candidate_available"]


def test_more_windows_in_one_session_do_not_dominate_metrics():
    frame = pd.DataFrame({"player_id": ["7"] * 11, "session_id": ["a"] * 10 + ["b"]})
    weights = session_weights(frame)
    assert weights[:10].sum() == pytest.approx(weights[-1])
    score = metrics(np.zeros(11), np.r_[np.zeros(10), 4], frame)
    assert score["mae_0_10"] == pytest.approx(2)
    assert score["within_one_point_fraction"] == pytest.approx(0.5)
    assert score["high_fatigue_underestimated_by_over_one_fraction"] is None


def sample(t, speed):
    return TrackSample(
        timestamp_s=t,
        speed_kmh=speed * 3.6,
        total_distance_km=0,
        linear_acceleration_mps2=0,
        x_m=10,
        y_m=10,
        gps_accuracy_m=3,
    )


def test_history_distinguishes_same_current_speed_and_does_not_fill_gaps():
    fresh = [sample(t, 1) for t in range(31)]
    worked = [sample(t, 6 if t < 60 else 1) for t in range(91)]
    a, b = fatigue_history_features(fresh), fatigue_history_features(worked)
    assert b["history_distance_m"] > a["history_distance_m"]
    assert b["history_high_speed_s"] > 0 == a["history_high_speed_s"]
    gap = fatigue_history_features(
        [sample(0, 2), sample(1, 2), sample(100, 2), sample(101, 2)]
    )
    assert gap["history_distance_m"] == pytest.approx(4)
    assert gap["history_observed_s"] == 2
    assert gap["history_coverage_ratio"] == pytest.approx(2 / 101)
    with pytest.raises(ValueError, match="chronological"):
        fatigue_history_features([sample(1, 2), sample(0, 2)])


def test_shared_snapshot_cutoff_and_cold_start_do_not_invent_fatigue(tmp_path):
    store = AIStore(f"sqlite:///{tmp_path / 'test.sqlite3'}")
    learner = PersonalLearner(
        store, tmp_path / "models", public_artifact=public_fixture()
    )
    try:
        assert learner.train_player("new")["status"] == "waiting_for_data"
        assert learner.active_artifact("new") is None
        for player in ["7", "8"]:
            store.record_window(
                player_id=player,
                session_id="same-id",
                mode="training",
                profile={},
                timestamp_s=30,
                features={"mean_speed_mps": 2},
                samples=[],
            )
            store.label_window(player, "same-id", 30, 3)
            store.complete_session(player, "same-id")
        cutoff = store.session("8", "same-id")["created_at"]
        prior, _ = store.training_snapshot(before=cutoff)
        assert {r["player_id"] for r in prior} == {"7"}
        with store.engine.begin() as connection:
            connection.execute(
                update(store.windows).values(reported_at="2099-01-01T00:00:00+00:00")
            )
        assert store.training_snapshot(before=cutoff)[0] == []
    finally:
        learner.close()
        store.close()


def test_api_saves_causal_history_with_each_labeled_window(tmp_path):
    app = create_app(
        tmp_path / "missing.joblib",
        database_url=f"sqlite:///{tmp_path / 'test.sqlite3'}",
        personal_models_root=tmp_path / "models",
    )
    with TestClient(app) as client:
        client.put(
            "/settings",
            json={"player": {"player_id": "7", "height_cm": 180, "weight_kg": 75}},
        ).raise_for_status()
        client.post(
            "/session/start", json={"session_id": "training", "mode": "training"}
        ).raise_for_status()
        for start in [0, 30]:
            samples = [sample(t, 2).model_dump() for t in range(start, start + 31)]
            response = client.post(
                "/analyze",
                json={
                    "player_id": "7",
                    "session_id": "training",
                    "source": "sensor",
                    "samples": samples,
                },
            )
            response.raise_for_status()
            assert (
                response.json()["hardware_features"]["history_observed_s"] == start + 30
            )
            client.post(
                "/reports",
                json={
                    "player_id": "7",
                    "session_id": "training",
                    "sample_end_timestamp_s": start + 30,
                    "fatigue_0_10": 2,
                },
            ).raise_for_status()
        app.state.ai_store.complete_session("7", "training")
        rows, _ = app.state.ai_store.training_snapshot("7")
        assert [r["history_distance_m"] for r in rows] == [60, 120]
        assert all(r["fatigue_0_10"] == 2 for r in rows)


def test_learner_evaluates_shared_candidates_without_using_future_players(
    tmp_path, monkeypatch
):
    import tacticaltrack.fatigue_models as module

    monkeypatch.setattr(module, "algorithms", lambda: ["random_forest"])
    store = AIStore(f"sqlite:///{tmp_path / 'test.sqlite3'}")
    learner = PersonalLearner(
        store,
        tmp_path / "models",
        public_artifact=public_fixture(),
        learning_policy="evaluated_selection",
    )

    def save(player):
        for session in range(4):
            for i in range(6):
                speed = 1 + i % 5
                f = motion_features(np.arange(31), np.full(31, speed))
                store.record_window(
                    player_id=player,
                    session_id=f"s-{session}",
                    mode="training",
                    profile={},
                    timestamp_s=30 + 30 * i,
                    features=f,
                    samples=[],
                )
                store.label_window(player, f"s-{session}", 30 + 30 * i, speed * 1.5)
            store.complete_session(player, f"s-{session}")

    try:
        save("earlier-donor")
        save("target")
        save("future-donor")
        result = learner.train_player("target")
        assert result["status"] == "activated"
        metadata = result["evaluation"]
        selection = metadata["model_selection"]
        assert selection["shared_candidates_available"]
        assert (
            len(selection["candidate_results"]) == 4
        )  # local/shared, with/without public
        assert metadata["evaluation_unseen_session_ids"] == ["s-3"]
        assert metadata["evaluation_metrics"]["session_count"] == 1
        assert all(
            p != "future-donor" for p, _ in metadata["evaluation_shared_session_keys"]
        )
        assert metadata["provenance"]["public_exertion_labels_used"] is False
        assert metadata["training_rows"] == 24
    finally:
        learner.close()
        store.close()
