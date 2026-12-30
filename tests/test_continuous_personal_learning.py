"""Temporary software fixtures: prospective feedback, not accuracy evidence."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_fatigue_models import sample
from test_personal_learning import add_session, feature, url

from tacticaltrack.ai_store import AIStore
from tacticaltrack.api import create_app
from tacticaltrack.fatigue_models import fit_candidate
from tacticaltrack.personal_learning import (
    CONTINUOUS_RF,
    PersonalLearner,
    continuous_algorithm,
)


@pytest.fixture(params=[None, CONTINUOUS_RF], ids=["default_blend", "legacy_rf"])
def calibrated(tmp_path, request):
    store = AIStore(url(tmp_path / "temporary.sqlite3"))
    learner = PersonalLearner(store, tmp_path / "models", learning_policy=request.param)
    for i in range(4):
        add_session(store, "7", f"s-{i}")
    assert learner.train_player("7")["status"] == "activated"
    try:
        yield store, learner
    finally:
        learner.close()
        store.close()


def feedback_session(store, learner, *, complete=True):
    artifact = learner.active_artifact("7")
    model, metadata = artifact["model"], artifact["metadata"]
    forecasts = []
    for i in range(6):
        values = feature(1 + i % 5)
        prediction = float(
            model.predict(pd.DataFrame([values])[metadata["feature_names"]])[0]
        )
        forecasts.append(prediction)
        store.record_window(
            player_id="7",
            session_id="feedback",
            mode="training",
            profile={},
            timestamp_s=30 + 30 * i,
            features=values,
            samples=[],
            prediction=prediction,
            model_version=metadata["model_version"],
        )
        # Deliberately unexpected answers must teach the next model too.
        store.label_window("7", "feedback", 30 + 30 * i, 10)
    if complete:
        store.complete_session("7", "feedback")
    return forecasts


def test_private_continuous_feedback_is_scored_before_refit(calibrated):
    store, learner = calibrated
    previous = store.active_model("7")
    forecasts = feedback_session(store, learner)
    result = learner.train_player("7")
    assert result["status"] == "activated"
    metadata = result["evaluation"]
    assert metadata["learning_policy"] == learner.learning_policy
    assert metadata["training_rows"] == 30
    assert (
        metadata["model_selection"]["selected_candidate"]
        == f"{continuous_algorithm(learner.learning_policy)}/personal/local_only"
    )
    assert [r["predicted"] for r in metadata["heldout_predictions"]] == forecasts
    assert metadata["mae_0_10"] == pytest.approx(
        np.mean(np.abs(10 - np.array(forecasts)))
    )
    assert all(
        r["model_version"] == previous["version"]
        for r in metadata["heldout_predictions"]
    )
    assert metadata["feedback_rows_added"] == 6
    # Independently refit exactly the accumulated real labels: expanding
    # history, not warm_start trees or training on the model's own guesses.
    frame = pd.DataFrame(store.training_snapshot("7")[0])
    names = metadata["feature_names"]
    oracle = fit_candidate(
        (continuous_algorithm(learner.learning_policy), False, False),
        frame,
        names,
        pd.DataFrame(),
        None,
    )
    np.testing.assert_allclose(
        learner.active_artifact("7")["model"].predict(frame[names]),
        oracle.predict(frame[names]),
    )
    assert learner.train_player("7")["status"] == "unchanged"


def test_unfinished_feedback_and_other_players_cannot_update_model(calibrated):
    store, learner = calibrated
    version = store.active_model("7")["version"]
    feedback_session(store, learner, complete=False)
    add_session(store, "other", "donor")
    assert learner.train_player("7")["status"] == "unchanged"
    assert store.active_model("7")["version"] == version
    assert learner.active_artifact("other") is None


def test_missing_forecasts_are_not_reconstructed_after_feedback(calibrated):
    store, learner = calibrated
    add_session(store, "7", "new")
    result = learner.train_player("7")
    assert result["status"] == "activated"
    metadata = result["evaluation"]
    assert metadata["evaluation_metrics"] is None
    assert metadata["mae_0_10"] is None
    assert metadata["heldout_predictions"] == []
    assert metadata["feedback_rows_without_pre_answer_prediction"] == 6


def test_late_answer_in_existing_completed_session_still_adapts(calibrated):
    store, learner = calibrated
    # A completed session may contain an unlabelled window. Once its genuine
    # answer arrives, the session ID is old but this window is new feedback.
    for timestamp in [30, 60]:
        store.record_window(
            player_id="7",
            session_id="late",
            mode="training",
            profile={},
            timestamp_s=timestamp,
            features=feature(3),
            samples=[],
        )
    store.complete_session("7", "late")
    assert learner.train_player("7")["status"] == "unchanged"
    store.label_window("7", "late", 30, 8)
    assert learner.train_player("7")["status"] == "activated"
    assert store.active_model("7")["metadata"]["training_rows"] == 25
    store.label_window("7", "late", 60, 9)
    result = learner.train_player("7")
    assert result["status"] == "activated"
    assert result["evaluation"]["training_rows"] == 26
    assert result["evaluation"]["evaluation_unseen_session_ids"] == []


def test_failed_continuous_fit_keeps_working_model(calibrated, monkeypatch):
    store, learner = calibrated
    version = store.active_model("7")["version"]
    add_session(store, "7", "new")

    def fail(*args, **kwargs):
        raise ValueError("temporary numerical failure")

    monkeypatch.setattr("tacticaltrack.personal_learning.fit_candidate", fail)
    job = learner.schedule("7")
    assert learner.wait(job)["status"] == "failed"
    assert store.active_model("7")["version"] == version


def test_continuous_mode_never_loads_donor_labels(calibrated, monkeypatch):
    store, learner = calibrated
    original = store.training_snapshot

    def own_only(player_id=None, **kwargs):
        assert player_id == "7" and not kwargs
        return original(player_id)

    monkeypatch.setattr(store, "training_snapshot", own_only)
    add_session(store, "7", "new")
    assert learner.train_player("7")["status"] == "activated"


def test_updated_model_is_served_and_saved_forecast_survives_api_feedback(
    calibrated, tmp_path
):
    store, learner = calibrated
    add_session(store, "7", "first-update")
    assert learner.train_player("7")["status"] == "activated"
    version = store.active_model("7")["version"]
    app = create_app(
        tmp_path / "missing.joblib",
        settings_path=tmp_path / "settings.json",
        shared_learning=(store, learner),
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
            "/session/start",
            json={
                "session_id": "api-feedback",
                "mode": "training",
            },
        ).raise_for_status()
        response = client.post(
            "/analyze",
            json={
                "player_id": "7",
                "session_id": "api-feedback",
                "source": "sensor",
                "samples": [sample(t, 2).model_dump() for t in range(31)],
            },
        )
        response.raise_for_status()
        diagnostics = response.json()["personal_prediction_reliability"]
        assert diagnostics["available"] is True
        assert diagnostics["calibrated_confidence"] is False
        assert diagnostics["component_diagnostics_available"] == (
            learner.learning_policy != CONTINUOUS_RF
        )
        with store.engine.connect() as connection:
            from sqlalchemy import select

            saved = (
                connection.execute(
                    select(store.windows).where(
                        store.windows.c.model_version == version,
                    )
                )
                .mappings()
                .one()
            )
        assert saved["reported_fatigue"] is None
        forecast = saved["predicted_fatigue"]
        assert forecast is not None
        client.post(
            "/reports",
            json={
                "player_id": "7",
                "session_id": "api-feedback",
                "sample_end_timestamp_s": 30,
                "fatigue_0_10": 9,
            },
        ).raise_for_status()
        result = client.post(
            "/session/finish",
            json={
                "session_id": "api-feedback",
                "completed": True,
            },
        )
        result.raise_for_status()
        job = learner.wait(result.json()["training_job_id"])
        assert job["status"] == "activated"
        metadata = store.active_model("7")["metadata"]
        assert metadata["heldout_predictions"][0]["predicted"] == forecast
        assert metadata["mae_0_10"] == pytest.approx(abs(9 - forecast))
        # A fresh reader loads the registered update, rather than its predecessor.
        reader = PersonalLearner(store, learner.models_root)
        try:
            assert (
                reader.active_artifact("7")["metadata"]["model_version"]
                == metadata["model_version"]
            )
        finally:
            reader.close()
