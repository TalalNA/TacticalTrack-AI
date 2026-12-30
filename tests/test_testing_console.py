"""The test page must exercise real AI functions without polluting player data."""

import warnings

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor

from tacticaltrack.ai_store import AIStore
from tacticaltrack.api import create_app
from tacticaltrack.fatigue_models import SessionScaler
from tacticaltrack.personal_learning import PersonalLearner
from tacticaltrack.testing import Inspection, inspect


def body(duration=30):
    return {
        "settings": {
            "player": {"player_id": "7", "height_cm": 180, "weight_kg": 75},
            "assignment": {
                "role": "Right winger",
                "instructions": [
                    {
                        "instruction_id": "width",
                        "instruction": "Keep the assigned width.",
                        "objective": "maintain_width",
                    }
                ],
            },
        },
        "samples": [
            {
                "timestamp_s": t,
                "speed_kmh": 7.2,
                "total_distance_km": t * 0.002,
                "linear_acceleration_mps2": 0,
                "x_m": 60,
                "y_m": 34,
                "gps_accuracy_m": 2,
            }
            for t in range(duration + 1)
        ],
    }


def test_inspection_is_read_only_and_retains_simulation_labels(tmp_path):
    app = create_app(
        tmp_path / "missing.joblib",
        database_url=f"sqlite:///{tmp_path / 'measured.sqlite3'}",
        personal_models_root=tmp_path / "models",
    )
    with TestClient(app) as client:
        settings = {"player": {"player_id": "8", "height_cm": 175, "weight_kg": 70}}
        client.put("/settings", json=settings).raise_for_status()
        before = client.get("/settings").json()
        request = body()
        request.update(fatigue_mode="manual_simulation", simulated_fatigue_0_10=9)
        response = client.post("/lab/inspect", json=request)
        response.raise_for_status()
        result = response.json()
        assert result["simulation_only"] and not result["saved"]
        assert result["fatigue"]["source"] == "manual_simulation"
        assert result["tactical_advice"]["status"] == "load_review_first"
        assert result["features"]["history_distance_m"] == 60
        assert app.state.ai_store.training_snapshot()[0] == []
        assert app.state.ai_store.history("7")["sessions"] == []
        assert client.get("/settings").json() == before
        request["fatigue_mode"] = "unavailable"
        del request["simulated_fatigue_0_10"]
        result = client.post("/lab/inspect", json=request).json()
        assert (
            result["tactical_advice"]["goal_evaluations"][0]["status"]
            == "below_position_target"
        )
        assert any(
            r["code"] == "coach_goal_maintain_width" for r in result["suggestions"]
        )
        disabled = next(
            r for r in result["suggestions"] if r["code"] == "fatigue_unavailable"
        )
        assert "disabled for this inspection" in disabled["instruction"]
        assert "No compatible model" not in disabled["instruction"]
        request["fatigue_mode"] = "active_model"
        missing = client.post("/lab/inspect", json=request).json()
        reason = next(
            r for r in missing["suggestions"] if r["code"] == "fatigue_unavailable"
        )
        assert "No active model for this player" in reason["instruction"]


def test_bad_inspection_inputs_give_actionable_validation_errors(tmp_path):
    with TestClient(create_app(tmp_path / "missing.joblib")) as client:
        request = body()
        request["simulated_fatigue_0_10"] = 3
        assert client.post("/lab/inspect", json=request).status_code == 422

        del request["simulated_fatigue_0_10"]
        request["phase_segments"] = [
            {"start_timestamp_s": 10, "phase": "in_possession"},
            {"start_timestamp_s": 0, "phase": "out_of_possession"},
        ]
        assert client.post("/lab/inspect", json=request).status_code == 422
        del request["phase_segments"]
        request["samples"][0]["x_m"] = 200
        assert client.post("/lab/inspect", json=request).status_code == 422


def test_old_coach_bookmark_redirects_to_the_current_console(tmp_path):
    with TestClient(create_app(tmp_path / "missing.joblib")) as client:
        response = client.get("/coach", follow_redirects=False)
        assert response.status_code == 307
        assert response.headers["location"] == "/#featureTests"
        assert client.get("/coach").status_code == 200


def test_public_model_needs_whole_session_and_confirmation():
    model = DummyRegressor(strategy="constant", constant=5).fit(
        pd.DataFrame({"duration_s": [600.0, 1200.0]}), [5.0, 5.0]
    )
    artifact = {"model": model, "metadata": {"feature_names": ["duration_s"]}}
    short = inspect(Inspection(**body()), public_artifact=artifact)
    assert short["public_session_model"]["status"] == "needs_full_session"
    request = body(600)
    assert (
        inspect(Inspection(**request), public_artifact=artifact)[
            "public_session_model"
        ]["status"]
        == "needs_full_session"
    )
    request["recording_starts_session"] = True
    result = inspect(Inspection(**request), public_artifact=artifact)
    assert result["public_session_model"]["estimated_session_exertion_0_10"] == 5
    assert result["fatigue"]["prediction_0_10"] is None


def test_inspection_does_not_guess_missing_history_for_an_active_model():
    model = DummyRegressor(strategy="constant", constant=3).fit(
        pd.DataFrame({"history_distance_m": [0.0, 100.0]}), [3.0, 3.0]
    )
    artifact = {
        "model": model,
        "metadata": {
            "feature_names": ["history_distance_m"],
            "history_feature_version": 1,
            "model_version": "fixture-model",
        },
    }

    class Learner:
        def active_artifact(self, player_id):
            return artifact

    request = body()
    request["fatigue_mode"] = "active_model"
    result = inspect(Inspection(**request), learner=Learner())
    assert result["fatigue"]["prediction_0_10"] is None
    assert "session history" in result["fatigue"]["error"]
    advice = next(
        r for r in result["suggestions"] if r["code"] == "fatigue_unavailable"
    )
    assert "session history" in advice["instruction"]
    assert "No compatible model" not in advice["instruction"]
    request["recording_starts_session"] = True
    result = inspect(Inspection(**request), learner=Learner())
    assert result["fatigue"]["prediction_0_10"] == 3


def test_phase_segments_do_not_label_unobserved_initial_phase():
    request = body()
    request["settings"]["assignment"]["instructions"][0]["phase"] = "in_possession"
    request["feedback"] = {"play_phase": "in_possession"}
    request["phase_segments"] = [{"start_timestamp_s": 20, "phase": "in_possession"}]
    result = inspect(Inspection(**request))
    assert result["tactical_advice"]["goal_evaluations"][0]["eligible_seconds"] == 10


def test_all_checks_use_disposable_data_and_do_not_modify_settings(tmp_path):
    app = create_app(
        tmp_path / "missing.joblib",
        public_model_path=tmp_path / "missing-public.joblib",
        database_url=f"sqlite:///{tmp_path / 'measured.sqlite3'}",
        personal_models_root=tmp_path / "models",
    )
    with TestClient(app) as client:
        client.put(
            "/settings",
            json={"player": {"player_id": "8", "height_cm": 175, "weight_kg": 70}},
        ).raise_for_status()
        before = client.get("/settings").json()
        result = client.post("/lab/checks").json()
        assert result["status"] == "passed", result
        assert result["simulation_only"] and not result["saved"]
        assert any(
            r["feature"] == "Shared model and player correction"
            and r["status"] == "passed"
            for r in result["checks"]
        )
        assert (
            result["details"]["learning_evaluation"]["data_origin"] == "demonstration"
        )
        assert (
            result["details"]["learning_evaluation"]["provenance"][
                "public_exertion_labels_used"
            ]
            is False
        )
        assert app.state.ai_store.training_snapshot()[0] == []
        assert app.state.ai_store.history("fixture-player")["sessions"] == []
        assert client.get("/settings").json() == before
        assert client.get("/lab/capabilities").json()[
            "generated_checks_use_temporary_database"
        ]


def test_algorithm_experiments_cannot_use_a_measured_database(tmp_path):
    store = AIStore(f"sqlite:///{tmp_path / 'measured.sqlite3'}")
    try:
        with pytest.raises(ValueError, match="isolated demonstration"):
            PersonalLearner(store, tmp_path / "models", experiment_mode=True)
    finally:
        store.close()


def test_weighted_scaling_is_finite_for_constant_history_columns():
    values = np.column_stack([np.full(24, 30.0), np.linspace(0, 100, 24)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        scaler = SessionScaler().fit(values, sample_weight=np.full(24, 1 / 6))
        result = scaler.transform(values)
    assert np.isfinite(result).all()
    assert np.allclose(result[:, 0], 0)
