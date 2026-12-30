"""Regression checks for the live-history and model maintenance review.

Only isolated temporary stores/artifacts and fictional sensor fixtures are used.
No athlete accuracy claim is derived from these software checks.
"""

from concurrent.futures import Future
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_integration import profile, window

from tacticaltrack.ai_store import AIStore
from tacticaltrack.api import create_app
from tacticaltrack.hardware import HARDWARE_FEATURE_VERSION
from tacticaltrack.numerics import validate_feature_values
from tacticaltrack.personal_learning import PersonalLearner


def application(tmp_path):
    return create_app(
        tmp_path / "missing.joblib",
        settings_path=tmp_path / "settings.json",
        database_url=f"sqlite:///{tmp_path / 'temporary.sqlite3'}",
        personal_models_root=tmp_path / "models",
    )


def test_console_loads_content_versioned_scripts_without_cached_html(tmp_path):
    import re

    with TestClient(application(tmp_path)) as client:
        response = client.get("/")
        assert response.headers["cache-control"] == "no-store"
        scripts = re.findall(r'src="(/assets/[^\"]+)"', response.text)
        assert len(scripts) == 2
        assert all("?v=" in path for path in scripts)
        for path in scripts:
            assert client.get(path).status_code == 200


def test_console_start_retry_preserves_history_and_next_prefix(tmp_path):
    app = application(tmp_path)
    with TestClient(app) as client:
        client.put("/settings", json=profile()).raise_for_status()
        request = {"session_id": "game", "mode": "inference"}
        client.post("/session/start", json=request).raise_for_status()
        client.post(
            "/analyze",
            json={
                "player_id": "7",
                "session_id": "game",
                "source": "sensor",
                **window(),
            },
        ).raise_for_status()
        response = client.post("/session/start", json=request)
        assert response.status_code == 200
        assert response.json()["status"] == "already_active"
        assert len(app.state.all_points) == 31
        next_result = client.post(
            "/analyze",
            json={
                "player_id": "7",
                "session_id": "game",
                "source": "sensor",
                **window(30),
            },
        )
        next_result.raise_for_status()
        features = next_result.json()["hardware_features"]
        assert features["history_observed_s"] == 60
        assert features["recovery_300s_effort_memory_m2_s2"] == pytest.approx(
            4 * (1 - np.exp(-60 / 300))
        )


def test_console_cannot_resume_saved_history_after_restart(tmp_path):
    with TestClient(application(tmp_path)) as client:
        client.put("/settings", json=profile()).raise_for_status()
        client.post("/session/start", json={"session_id": "old"}).raise_for_status()
        client.post(
            "/analyze",
            json={
                "player_id": "7",
                "session_id": "old",
                "source": "sensor",
                **window(),
            },
        ).raise_for_status()
    with TestClient(application(tmp_path)) as client:
        response = client.post("/session/start", json={"session_id": "old"})
        assert response.status_code == 409
        client.post("/session/start", json={"session_id": "new"}).raise_for_status()


@pytest.mark.parametrize(
    "values",
    [
        {
            "recovery_60s_observed_s": 10,
            "recovery_60s_stationary_s": 8,
            "recovery_60s_low_activity_s": 3,
        },
        {
            "recovery_60s_observed_s": 10,
            "recovery_60s_low_activity_s": 8,
            "recovery_60s_high_speed_s": 8,
        },
        {"history_observed_s": 10, "observed_since_last_gap_s": 15},
        {"observed_since_last_gap_s": 10, "current_stationary_streak_s": 15},
    ],
)
def test_inconsistent_recovery_measurements_are_rejected(values):
    with pytest.raises(ValueError):
        validate_feature_values(pd.DataFrame([values]))


def test_completed_training_futures_do_not_accumulate_forever(tmp_path):
    store = AIStore(
        f"sqlite:///{tmp_path / 'demo.sqlite3'}", data_origin="demonstration"
    )
    learner = PersonalLearner(store, tmp_path / "models")
    try:
        for i in range(64):
            future = Future()
            future.set_result(None)
            learner.futures[f"completed-{i}"] = future
        job = learner.schedule("7")
        assert learner.wait(job)["status"] == "waiting_for_data"
        assert not any(key.startswith("completed-") for key in learner.futures)
    finally:
        learner.close()
        store.close()


def test_unknown_recovery_contract_cannot_be_loaded_as_compatible(tmp_path):
    store = AIStore(
        f"sqlite:///{tmp_path / 'demo.sqlite3'}", data_origin="demonstration"
    )
    learner = PersonalLearner(store, tmp_path / "models")
    metadata = {
        "player_id": "7",
        "model_version": "future-version",
        "hardware_feature_version": HARDWARE_FEATURE_VERSION,
        "task": "window_fatigue",
        "data_origin": "demonstration",
        "recovery_feature_version": 999,
    }
    path = learner.models_root / "future.joblib"
    joblib.dump({"model": None, "metadata": metadata}, path)
    store.save_model(
        player_id="7",
        version="future-version",
        status="active",
        artifact_path=path,
        dataset_hash="fixture",
        metadata=metadata,
    )
    try:
        with pytest.raises(ValueError, match="feature contract"):
            learner.active_artifact("7")
    finally:
        learner.close()
        store.close()


@pytest.mark.parametrize(
    "fault",
    [
        "unknown_contract",
        "missing_artifact",
        "missing_metadata",
        "invalid_metadata",
        "missing_identity",
        "missing_model",
        "missing_features",
        "invalid_features",
        "corrupt_artifact",
    ],
)
def test_unusable_model_does_not_interrupt_measured_collection(tmp_path, fault):
    app = application(tmp_path)
    with TestClient(app) as client:
        metadata = {
            "player_id": "7",
            "model_version": "fixture",
            "hardware_feature_version": HARDWARE_FEATURE_VERSION,
            "task": "window_fatigue",
            "data_origin": "measured",
            "recovery_feature_version": 999,
        }
        path = app.state.learner.models_root / "fixture.joblib"
        if fault == "unknown_contract":
            joblib.dump({"model": None, "metadata": metadata}, path)
        elif fault != "missing_artifact":
            from sklearn.dummy import DummyRegressor

            metadata["recovery_feature_version"] = None
            metadata["feature_names"] = ["duration_s"]
            artifact = {"model": DummyRegressor(), "metadata": dict(metadata)}
            if fault == "missing_metadata":
                artifact.pop("metadata")
            elif fault == "invalid_metadata":
                artifact["metadata"] = None
            elif fault == "missing_identity":
                artifact["metadata"].pop("player_id")
            elif fault == "missing_model":
                artifact.pop("model")
            elif fault == "missing_features":
                artifact["metadata"].pop("feature_names")
            elif fault == "invalid_features":
                artifact["metadata"]["feature_names"] = [None]
            if fault == "corrupt_artifact":
                path.write_bytes(b"not a model")
            else:
                joblib.dump(artifact, path)
        app.state.ai_store.save_model(
            player_id="7",
            version="fixture",
            status="active",
            artifact_path=path,
            dataset_hash="fixture",
            metadata=metadata,
        )
        client.put("/settings", json=profile()).raise_for_status()
        client.post(
            "/session/start", json={"session_id": "game", "mode": "inference"}
        ).raise_for_status()
        response = client.post(
            "/analyze",
            json={
                "player_id": "7",
                "session_id": "game",
                "source": "sensor",
                **window(),
            },
        )
        response.raise_for_status()
        assert response.json()["estimated_personal_fatigue_0_10"] is None
        assert response.json()["personal_model_error"]
        assert response.json()["stored_window_id"]


def test_demonstration_refreshes_data_on_rerun_without_changing_controls(monkeypatch):
    # Exercise only a small literal template; no real/generated report is edited.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from demonstrate_real_recovery import update_replay_data

    template = '<input id="control"><script type="application/json" id="tt-recovery-data">__REPLAY_PAYLOAD__</script><script type="application/json" data-viz-chart>__CHART_CONFIG__</script>'
    first = update_replay_data(template, {"step": 1}, {"rows": [1]})
    second = update_replay_data(first, {"step": 2}, {"rows": [2]})
    assert '"step": 2' in second and '"rows": [2]' in second
    assert '"step": 1' not in second
    assert '<input id="control">' in second
    with pytest.raises(ValueError):
        update_replay_data("missing template", {}, {})
