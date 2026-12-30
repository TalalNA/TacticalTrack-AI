"""Analytical motion oracles and fictional software fixtures, not athlete data."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_fatigue_models import sample

from tacticaltrack.ai_store import AIStore
from tacticaltrack.api import create_app
from tacticaltrack.fatigue_models import feature_columns, fit_candidate
from tacticaltrack.hardware import fatigue_history_features, motion_features
from tacticaltrack.numerics import validate_feature_values
from tacticaltrack.personal_learning import PersonalLearner
from tacticaltrack.recovery import (
    RECOVERY_FEATURES,
    RECOVERY_HORIZONS_S,
    movement_recovery_features,
)


def summarize(times, speeds):
    return movement_recovery_features(times, speeds, high_speed_mps=5.5)


def run_then_rest(rest_seconds):
    # Exactly 60 observed high-speed seconds, then rest. Endpoint interval
    # classification is deliberate, matching the existing sprint-time contract.
    return [sample(t, 6 if t <= 60 else 0) for t in range(61 + rest_seconds)]


def test_effort_and_rest_follow_independent_closed_form_solution():
    worked = fatigue_history_features(run_then_rest(0))
    rested = fatigue_history_features(run_then_rest(30))
    for h in RECOVERY_HORIZONS_S:
        name = f"recovery_{h}s_effort_memory_m2_s2"
        expected = 36 * (1 - np.exp(-60 / h))
        assert worked[name] == pytest.approx(expected)
        assert rested[name] == pytest.approx(expected * np.exp(-30 / h))
    assert rested["current_stationary_streak_s"] == 30
    assert rested["current_low_activity_streak_s"] == 30
    assert rested["history_high_speed_bouts"] == 1
    assert rested["recovery_60s_low_activity_s"] == 30
    assert rested["recovery_60s_high_speed_s"] == 30
    assert set(RECOVERY_FEATURES).issubset(rested)


def test_fresh_and_previously_worked_rest_are_different_inputs():
    fresh = fatigue_history_features([sample(t, 0) for t in range(31)])
    tired = fatigue_history_features(run_then_rest(30))
    assert (
        fresh["current_stationary_streak_s"]
        == tired["current_stationary_streak_s"]
        == 30
    )
    assert fresh["recovery_300s_effort_memory_m2_s2"] == 0
    assert tired["recovery_300s_effort_memory_m2_s2"] > 0


def test_observed_long_break_retains_slower_workload_memory():
    result = fatigue_history_features(run_then_rest(600))
    assert result["current_stationary_streak_s"] == 600
    assert result["recovery_60s_high_speed_s"] == 0
    assert result["recovery_300s_high_speed_s"] == 0
    assert result["recovery_900s_high_speed_s"] == 60
    assert (
        result["recovery_900s_effort_memory_m2_s2"]
        > result["recovery_60s_effort_memory_m2_s2"]
    )
    validate_feature_values(pd.DataFrame([result]))


def test_gap_does_not_become_recovery_or_erase_prior_work():
    result = summarize([0, 1, 601, 602], [6, 6, 0, 0])
    assert result["history_unknown_s"] == 600
    assert result["current_stationary_streak_s"] == 1
    assert result["observed_since_last_gap_s"] == 1
    assert result["recovery_300s_observed_s"] == 1
    for h in RECOVERY_HORIZONS_S:
        expected = 36 * (1 - np.exp(-1 / h)) * np.exp(-1 / h)
        assert result[f"recovery_{h}s_effort_memory_m2_s2"] == pytest.approx(expected)
    missing = summarize([0, 600], [0, 0])
    assert missing["current_stationary_streak_s"] is None
    assert missing["recovery_60s_stationary_s"] is None
    assert missing["recovery_60s_effort_memory_m2_s2"] is None


def test_memory_and_durations_do_not_depend_on_packet_density():
    coarse_t = np.arange(121, dtype=float)
    dense_t = np.arange(0, 120.25, 0.25)
    a = summarize(coarse_t, np.full(len(coarse_t), 6.0))
    b = summarize(dense_t, np.full(len(dense_t), 6.0))
    assert a == pytest.approx(b)


def test_recent_window_clips_partial_interval_distance_exactly():
    times = np.arange(0, 63, 1.5)
    speeds = times / 10
    result = summarize(times, speeds)
    end, start = times[-1], times[-1] - 60
    # Integral of v(t)=t/10 over the last 60 seconds.
    assert result["recovery_60s_distance_m"] == pytest.approx((end**2 - start**2) / 20)
    assert result["recovery_60s_observed_s"] == 60
    assert result["recovery_60s_coverage_ratio"] == 1


@pytest.mark.parametrize(
    "times,speeds",
    [
        ([0, 1, 1], [0, 1, 2]),
        ([0, 1], [0, np.nan]),
        ([0, 1], [0, 16]),
        ([0, np.inf], [0, 1]),
    ],
)
def test_invalid_recovery_measurements_are_rejected(times, speeds):
    with pytest.raises(ValueError):
        summarize(times, speeds)


@pytest.mark.parametrize(
    "values",
    [
        {"recovery_60s_observed_s": 61},
        {"recovery_60s_observed_s": 5, "recovery_60s_stationary_s": 6},
        {"recovery_60s_effort_memory_m2_s2": 226},
        {"recovery_60s_coverage_ratio": 1.1},
    ],
)
def test_impossible_recovery_inputs_are_rejected_at_inference(values):
    with pytest.raises(ValueError):
        validate_feature_values(pd.DataFrame([values]))


def test_personal_forests_can_learn_different_recovery_from_same_motion():
    # Explicitly invented reports test model capability only. They are never
    # saved in the measured database or presented as performance measurements.
    rests = [30, 60, 120, 240, 360, 600]
    inputs = []
    for rest in rests:
        samples = run_then_rest(rest)
        inputs.append(
            {
                **motion_features(
                    [p.timestamp_s for p in samples[-31:]],
                    [p.speed_kmh / 3.6 for p in samples[-31:]],
                ),
                **fatigue_history_features(samples),
            }
        )
    models = []
    for player, answers in [("fast", [8, 7, 5, 3, 2, 1]), ("slow", [9, 9, 8, 7, 6, 5])]:
        frame = pd.DataFrame(
            [
                {
                    **x,
                    "player_id": player,
                    "session_id": str(day),
                    "fatigue_0_10": answer,
                }
                for day in range(4)
                for x, answer in zip(inputs, answers)
            ]
        )
        names = feature_columns(frame)
        assert set(RECOVERY_FEATURES).issubset(names)
        models.append(
            fit_candidate(
                ("random_forest", False, False), frame, names, pd.DataFrame(), None
            ).predict(pd.DataFrame(inputs)[names])
        )
    assert models[0][0] > models[0][-1] + 2
    assert models[1][-1] > models[0][-1] + 2


def test_live_api_preserves_effort_across_rest_without_game_answers(tmp_path):
    app = create_app(
        tmp_path / "missing.joblib",
        settings_path=tmp_path / "settings.json",
        database_url=f"sqlite:///{tmp_path / 'temporary.sqlite3'}",
        personal_models_root=tmp_path / "models",
    )
    with TestClient(app) as client:
        client.put(
            "/settings",
            json={
                "player": {
                    "player_id": "7",
                    "height_cm": 180,
                    "weight_kg": 75,
                }
            },
        ).raise_for_status()
        client.post(
            "/session/start", json={"session_id": "game", "mode": "inference"}
        ).raise_for_status()

        def analyze(points):
            response = client.post(
                "/analyze",
                json={
                    "player_id": "7",
                    "session_id": "game",
                    "source": "sensor",
                    "samples": [p.model_dump() for p in points],
                },
            )
            response.raise_for_status()
            return response.json()["hardware_features"]

        samples = run_then_rest(30)
        first = analyze(samples[:61])
        second = analyze(samples[60:])
        assert first["current_high_speed_streak_s"] == 60
        assert second["current_stationary_streak_s"] == 30
        assert second["recovery_300s_effort_memory_m2_s2"] == pytest.approx(
            first["recovery_300s_effort_memory_m2_s2"] * np.exp(-30 / 300)
        )
        assert app.state.ai_store.training_snapshot("7")[0] == []
        assert app.state.ai_store.active_model("7") is None


def test_recovery_features_persist_train_and_reload_in_private_model(tmp_path):
    # Explicit demonstration origin; all labels here are software fixtures.
    store = AIStore(
        f"sqlite:///{tmp_path / 'demo.sqlite3'}", data_origin="demonstration"
    )
    learner = PersonalLearner(store, tmp_path / "models")
    templates = []
    for rest, answer in zip([30, 60, 120, 240, 360, 600], [8, 7, 5, 3, 2, 1]):
        recording = run_then_rest(rest)
        templates.append(
            (
                {
                    **motion_features(
                        [p.timestamp_s for p in recording[-31:]],
                        [p.speed_kmh / 3.6 for p in recording[-31:]],
                    ),
                    **fatigue_history_features(recording),
                },
                answer,
            )
        )
    try:
        for day in range(4):
            for index, (values, answer) in enumerate(templates):
                store.record_window(
                    player_id="7",
                    session_id=str(day),
                    mode="training",
                    profile={},
                    timestamp_s=30 + index * 30,
                    features=values,
                    samples=[],
                )
                store.label_window("7", str(day), 30 + index * 30, answer)
            store.complete_session("7", str(day))
        result = learner.train_player("7")
        assert result["status"] == "activated"
        metadata = result["evaluation"]
        assert metadata["recovery_feature_version"] == 1
        assert metadata["learning_version"] == 6
        assert set(RECOVERY_FEATURES).issubset(metadata["feature_names"])
        assert store.active_model("other") is None
        rows, _ = store.training_snapshot("7")
        assert (
            rows[0]["recovery_300s_effort_memory_m2_s2"]
            == templates[0][0]["recovery_300s_effort_memory_m2_s2"]
        )
        reader = PersonalLearner(store, learner.models_root)
        try:
            reloaded = reader.active_artifact("7")
            inputs = pd.DataFrame([x for x, _ in templates])[metadata["feature_names"]]
            np.testing.assert_allclose(
                reloaded["model"].predict(inputs),
                learner.active_artifact("7")["model"].predict(inputs),
            )
        finally:
            reader.close()
    finally:
        learner.close()
        store.close()
