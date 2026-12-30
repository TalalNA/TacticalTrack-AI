"""Distance/sprint workload invariants. All recordings and labels are fictional."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from tacticaltrack.ai_store import AIStore
from tacticaltrack.api import create_app
from tacticaltrack.coaching import PlayerProfile, TrackSample
from tacticaltrack.fatigue_models import algorithms, feature_columns, fit_candidate
from tacticaltrack.hardware import (
    PERSONAL_WORKLOAD_FEATURES,
    SPRINT_BAND_SPEED_MPS,
    fatigue_history_features,
    features_from_track,
    motion_features,
    personal_workload_features,
)
from tacticaltrack.numerics import validate_feature_values
from tacticaltrack.personal_learning import PersonalLearner
from tacticaltrack.regression import train_report_model

PROFILE = PlayerProfile(player_id="7", height_cm=180, weight_kg=75)


def points(times, speed=6.0, before_m=0):
    times = np.asarray(times, float)
    speeds = (
        np.full(len(times), speed, dtype=float)
        if np.isscalar(speed)
        else np.asarray(speed, float)
    )
    distance = np.r_[0, np.cumsum((speeds[:-1] + speeds[1:]) * 0.5 * np.diff(times))]
    acceleration = np.r_[0, np.diff(speeds) / np.diff(times)]
    position = (10 + distance) % 210
    position = np.where(position <= 105, position, 210 - position)
    return [
        TrackSample(
            timestamp_s=t,
            speed_kmh=v * 3.6,
            total_distance_km=(before_m + d) / 1000,
            linear_acceleration_mps2=a,
            x_m=x,
            y_m=34,
            gps_accuracy_m=2,
        )
        for t, v, d, a, x in zip(times, speeds, distance, acceleration, position)
    ]


def test_total_distance_window_distance_and_sprint_seconds_have_distinct_scopes():
    recording = points(np.arange(61), before_m=4000)
    features = features_from_track(recording, PROFILE)
    assert features["reported_total_distance_m"] == pytest.approx(4360)
    assert features["distance_from_speed_m"] == pytest.approx(180)  # Last 30 seconds.
    assert features["window_sprint_time_s"] == 30
    assert fatigue_history_features(recording)["history_high_speed_s"] == 60


def test_sprint_time_uses_elapsed_seconds_not_packet_count():
    recording = points([0, 0.5, 1.5, 3, 5, 7, 9, 11], speed=[6, 6, 6, 0, 0, 6, 6, 0])
    features = features_from_track(recording, PROFILE)
    assert features["window_sprint_time_s"] == pytest.approx(5.5)
    assert fatigue_history_features(recording)["history_high_speed_s"] == pytest.approx(
        5.5
    )
    coarse = personal_workload_features(points(np.arange(31)))
    dense = personal_workload_features(points(np.arange(0, 30.25, 0.25)))
    assert coarse == pytest.approx(dense)


def test_missing_time_is_not_filled_as_sprinting_or_integrated_distance():
    times = list(range(11)) + list(range(20, 31))
    recording = points(times, speed=[2] * 11 + [6] * 11)
    workload = personal_workload_features(recording)
    history = fatigue_history_features(recording)
    assert workload["window_sprint_time_s"] == 10
    assert history["history_high_speed_s"] == 10
    assert history["history_distance_m"] == pytest.approx(80)
    assert workload["reported_total_distance_m"] == pytest.approx(120)
    unavailable = personal_workload_features(points([0, 30]))
    assert unavailable["window_sprint_time_s"] is None


def test_sprint_threshold_is_shared_and_inclusive():
    at_threshold = points(np.arange(31), speed=SPRINT_BAND_SPEED_MPS)
    below = points(np.arange(31), speed=SPRINT_BAND_SPEED_MPS - 1e-6)
    for recording, expected in [(at_threshold, 30), (below, 0)]:
        assert (
            features_from_track(recording, PROFILE)["window_sprint_time_s"] == expected
        )
        assert fatigue_history_features(recording)["history_high_speed_s"] == expected


def test_prior_distance_changes_without_faking_a_change_in_current_movement():
    fresh = features_from_track(points(np.arange(31), before_m=0), PROFILE)
    worked = features_from_track(points(np.arange(31), before_m=5000), PROFILE)
    assert worked["reported_total_distance_m"] - fresh[
        "reported_total_distance_m"
    ] == pytest.approx(5000)
    assert {k: v for k, v in fresh.items() if k != "reported_total_distance_m"} == {
        k: v for k, v in worked.items() if k != "reported_total_distance_m"
    }


def test_workload_rejects_distance_reset_even_before_the_rolling_window():
    recording = points(np.arange(61))
    recording[1] = recording[1].model_copy(update={"total_distance_km": 100})
    with pytest.raises(ValueError, match="nondecreasing"):
        personal_workload_features(recording)


def test_legacy_snapshot_derives_workload_from_raw_samples_without_rewriting_data(
    tmp_path,
):
    store = AIStore(f"sqlite:///{tmp_path / 'learning.sqlite3'}")
    recording = points(np.arange(31), before_m=3000)
    legacy = motion_features(np.arange(31), np.full(31, 6.0))
    try:
        store.record_window(
            player_id="7",
            session_id="old",
            mode="training",
            profile={},
            timestamp_s=30,
            features=legacy,
            samples=[p.model_dump() for p in recording],
        )
        store.label_window("7", "old", 30, 7)
        store.complete_session("7", "old")
        rows, _ = store.training_snapshot("7")
        assert rows[0]["reported_total_distance_m"] == pytest.approx(3180)
        assert rows[0]["window_sprint_time_s"] == 30
        assert rows[0]["fatigue_0_10"] == 7
        with store.engine.connect() as connection:
            saved = connection.execute(
                select(store.windows.c.features_json)
            ).scalar_one()
        assert json.loads(saved) == legacy
    finally:
        store.close()


def test_missing_legacy_samples_do_not_become_zero_workload(tmp_path):
    store = AIStore(f"sqlite:///{tmp_path / 'learning.sqlite3'}")
    try:
        store.record_window(
            player_id="7",
            session_id="old",
            mode="training",
            profile={},
            timestamp_s=30,
            features=motion_features(np.arange(31), np.ones(31)),
            samples=[],
        )
        store.label_window("7", "old", 30, 2)
        store.complete_session("7", "old")
        rows, _ = store.training_snapshot("7")
        assert all(name not in rows[0] for name in PERSONAL_WORKLOAD_FEATURES)
    finally:
        store.close()


def test_live_overlapping_windows_accumulate_sprint_time_only_once(tmp_path):
    app = create_app(
        tmp_path / "missing.joblib",
        database_url=f"sqlite:///{tmp_path / 'learning.sqlite3'}",
        personal_models_root=tmp_path / "models",
    )
    recording = points(np.arange(46), before_m=2000)
    with TestClient(app) as client:
        client.put(
            "/settings", json={"player": PROFILE.model_dump()}
        ).raise_for_status()
        client.post(
            "/session/start", json={"session_id": "training"}
        ).raise_for_status()
        for window, end in [(recording[:31], 30), (recording[15:], 45)]:
            response = client.post(
                "/analyze",
                json={
                    "player_id": "7",
                    "session_id": "training",
                    "source": "sensor",
                    "samples": [p.model_dump() for p in window],
                },
            )
            response.raise_for_status()
            features = response.json()["hardware_features"]
            assert features["window_sprint_time_s"] == 30
            assert features["history_high_speed_s"] == end
            assert features["reported_total_distance_m"] == pytest.approx(
                2000 + end * 6
            )
            client.post(
                "/reports",
                json={
                    "player_id": "7",
                    "session_id": "training",
                    "sample_end_timestamp_s": end,
                    "fatigue_0_10": 7,
                },
            ).raise_for_status()
        app.state.ai_store.complete_session("7", "training")
        rows, _ = app.state.ai_store.training_snapshot("7")
        assert [r["history_high_speed_s"] for r in rows] == [30, 45]


@pytest.mark.parametrize("algorithm", algorithms())
def test_candidates_can_learn_distance_and_sprint_effects_from_labels(algorithm):
    # A deliberately artificial relation checks input wiring, not athlete accuracy.
    frame = pd.DataFrame(
        [
            {
                "player_id": "fixture",
                "session_id": str(session),
                "reported_total_distance_m": distance,
                "window_sprint_time_s": sprint,
                "fatigue_0_10": 1 + 0.001 * distance + 0.1 * sprint,
            }
            for session in range(6)
            for distance in [0, 1000, 2000]
            for sprint in [0, 15, 30]
        ]
    )
    model = fit_candidate(
        (algorithm, False, False),
        frame,
        PERSONAL_WORKLOAD_FEATURES,
        pd.DataFrame(),
        None,
    )
    probe = pd.DataFrame(
        {"reported_total_distance_m": [0, 2000, 0], "window_sprint_time_s": [0, 0, 30]}
    )
    predictions = model.predict(probe)
    assert predictions[1] > predictions[0] + 0.1
    assert predictions[2] > predictions[0] + 0.1


def test_personal_training_registers_workload_inputs_and_definitions(tmp_path):
    store = AIStore(f"sqlite:///{tmp_path / 'learning.sqlite3'}")
    learner = PersonalLearner(store, tmp_path / "models")
    try:
        for session in range(4):
            for index in range(6):
                recording = points(np.arange(31), before_m=index * 500)
                features = features_from_track(recording, PROFILE)
                assert set(PERSONAL_WORKLOAD_FEATURES).issubset(
                    feature_columns(pd.DataFrame([features]))
                )
                store.record_window(
                    player_id="7",
                    session_id=str(session),
                    mode="training",
                    profile=PROFILE.model_dump(),
                    timestamp_s=index * 40 + 30,
                    features=features,
                    samples=[p.model_dump() for p in recording],
                )
                store.label_window("7", str(session), index * 40 + 30, 1 + index * 1.5)
            store.complete_session("7", str(session))
        result = learner.train_player("7")
        assert result["status"] == "activated"
        metadata = result["evaluation"]
        assert set(PERSONAL_WORKLOAD_FEATURES).issubset(metadata["feature_names"])
        assert metadata["personal_workload_feature_version"] == 1
        assert metadata["history_feature_version"] is None
        assert metadata["workload_definition"][
            "sprint_band_speed_kmh"
        ] == pytest.approx(19.8)
    finally:
        learner.close()
        store.close()


@pytest.mark.parametrize(
    "features",
    [
        {"duration_s": 30, "window_sprint_time_s": 31},
        {"history_observed_s": 20, "history_high_speed_s": 21},
    ],
)
def test_sprint_seconds_cannot_exceed_observed_seconds(features):
    with pytest.raises(ValueError, match="cannot exceed"):
        validate_feature_values(pd.DataFrame([features]))


def test_offline_personal_training_accepts_explicit_workload_columns(tmp_path):
    rows = []
    for session in range(8):
        for index in range(6):
            features = features_from_track(
                points(np.arange(31), speed=1 + index, before_m=index * 500), PROFILE
            )
            rows.append(
                {
                    **features,
                    "player_id": "7",
                    "session_id": str(session),
                    "source": "sensor",
                    "sample_end_timestamp_s": index * 40 + 30,
                    "fatigue_0_10": 1 + index * 1.5,
                }
            )
    path = tmp_path / "fixture-reports.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    report = train_report_model(
        path, tmp_path / "personal.joblib", task="window_fatigue"
    )
    assert set(PERSONAL_WORKLOAD_FEATURES).issubset(report["feature_names"])
    assert report["personal_workload_feature_version"] == 1
