"""All fixtures use temporary databases; no synthetic labels enter project data."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.dialects import mssql
from sqlalchemy.schema import CreateTable

from tacticaltrack.ai_store import AIStore, StoreConflict
from tacticaltrack.api import create_app
from tacticaltrack.hardware import motion_features
from tacticaltrack.personal_learning import PersonalLearner


def url(path):
    return f"sqlite:///{path}"


def feature(speed=2):
    return {
        **motion_features(np.arange(31), np.full(31, speed)),
        "height_cm": 180,
        "weight_kg": 75,
    }


def add_session(store, player, name, *, label_offset=0, mode="training", complete=True):
    for i in range(6):
        speed = 1 + i % 5
        store.record_window(
            player_id=player,
            session_id=name,
            mode=mode,
            profile={"player_id": player, "height_cm": 180, "weight_kg": 75},
            timestamp_s=30 + i * 30,
            features=feature(speed),
            samples=[{"fixture": "temporary unit test"}],
        )
        if mode == "training":
            store.label_window(
                player, name, 30 + i * 30, min(10, speed * 1.5 + label_offset)
            )
    if complete:
        store.complete_session(player, name)


def test_database_persists_values_and_keeps_predictions_separate_from_labels(tmp_path):
    path = tmp_path / "learning.sqlite3"
    store = AIStore(url(path))
    kwargs = dict(
        player_id="7",
        session_id="s",
        mode="training",
        profile={"weight_kg": 75},
        timestamp_s=30,
        features=feature(),
        samples=[{"speed_kmh": 7.2}],
        prediction=8.0,
    )
    identifier = store.record_window(**kwargs)
    assert store.record_window(**kwargs) == identifier
    with pytest.raises(StoreConflict):
        store.record_window(**{**kwargs, "features": feature(3)})
    with store.engine.connect() as connection:
        saved = connection.execute(select(store.windows)).mappings().one()
        assert saved["predicted_fatigue"] == 8
        assert saved["reported_fatigue"] is None
    assert store.training_snapshot("7")[0] == []
    store.label_window("7", "s", 30, 2)
    with pytest.raises(StoreConflict):
        store.label_window("7", "s", 30, 2)
    assert store.training_snapshot("7")[0] == []  # active sessions cannot train
    store.complete_session("7", "s")
    store.close()
    reopened = AIStore(url(path))
    rows, _ = reopened.training_snapshot("7")
    assert len(rows) == 1 and rows[0]["fatigue_0_10"] == 2
    assert rows[0]["peak_deceleration_mps2"] == 0
    reopened.close()


def test_inference_sessions_do_not_ask_for_or_generate_labels(tmp_path):
    store = AIStore(url(tmp_path / "learning.sqlite3"))
    add_session(store, "7", "game", mode="inference")
    assert store.training_snapshot("7")[0] == []
    with pytest.raises(StoreConflict, match="Inference"):
        store.label_window("7", "game", 30, 8)
    assert store.status("7")["saved_sessions"] == 1
    store.close()


def test_single_player_model_learns_cumulative_sessions_and_survives_restart(tmp_path):
    store = AIStore(url(tmp_path / "learning.sqlite3"))
    learner = PersonalLearner(store, tmp_path / "models")
    for i in range(3):
        add_session(store, "7", f"s-{i}")
    first = learner.schedule("7")
    assert learner.wait(first)["status"] == "waiting_for_data"
    add_session(store, "7", "s-3")
    job = learner.schedule("7")
    assert learner.wait(job)["status"] == "activated"
    active = store.active_model("7")
    metadata = active["metadata"]
    assert metadata["training_rows"] == 24
    assert set(metadata["evaluation_train_session_ids"]).isdisjoint(
        metadata["evaluation_unseen_session_ids"]
    )
    assert set(metadata["training_session_ids"]) == {"s-0", "s-1", "s-2", "s-3"}
    assert "fatigue_0_10" not in metadata["feature_names"]
    assert learner.active_artifact("another-player") is None
    assert learner.train_player("7")["status"] == "unchanged"
    learner.close()
    store.close()
    reopened = AIStore(url(tmp_path / "learning.sqlite3"))
    loaded = PersonalLearner(reopened, tmp_path / "models")
    assert loaded.active_artifact("7")["metadata"]["model_version"] == active["version"]
    add_session(reopened, "7", "s-4")
    next_job = loaded.schedule("7")
    assert loaded.wait(next_job)["status"] == "activated"
    next_model = reopened.active_model("7")
    assert next_model["version"] != active["version"]
    assert next_model["metadata"]["training_rows"] == 30
    assert next_model["metadata"]["evaluation_unseen_session_ids"] == ["s-4"]
    loaded.close()
    reopened.close()


def test_bad_candidate_is_rejected_without_replacing_active_model(tmp_path):
    store = AIStore(url(tmp_path / "learning.sqlite3"))
    learner = PersonalLearner(
        store, tmp_path / "models", learning_policy="evaluated_selection"
    )
    for i in range(4):
        add_session(store, "7", f"s-{i}")
    assert learner.train_player("7")["status"] == "activated"
    before = store.active_model("7")["version"]
    # A contradictory new session makes the old relation a worse predictor than
    # a simple average on that unseen session. It must not activate blindly.
    for i in range(6):
        speed = 1 + i % 5
        store.record_window(
            player_id="7",
            session_id="contradictory",
            mode="training",
            profile={},
            timestamp_s=30 + i * 30,
            features=feature(speed),
            samples=[],
        )
        store.label_window("7", "contradictory", 30 + i * 30, 5)
    store.complete_session("7", "contradictory")
    result = learner.train_player("7")
    assert result["status"] == "rejected"
    assert store.active_model("7")["version"] == before
    learner.close()
    store.close()


def test_player_training_data_does_not_cross_player_boundaries(tmp_path):
    store = AIStore(url(tmp_path / "learning.sqlite3"))
    add_session(store, "7", "same-id", label_offset=0)
    add_session(store, "8", "same-id", label_offset=1)
    seven, _ = store.training_snapshot("7")
    eight, _ = store.training_snapshot("8")
    assert {r["player_id"] for r in seven} == {"7"}
    assert {r["player_id"] for r in eight} == {"8"}
    assert seven[0]["fatigue_0_10"] != eight[0]["fatigue_0_10"]
    store.close()


def test_queued_jobs_recover_after_restart(tmp_path):
    store = AIStore(url(tmp_path / "learning.sqlite3"))
    identifier = store.queue_job("7")
    assert store.claim_job(identifier)
    assert store.job(identifier)["status"] == "running"
    learner = PersonalLearner(store, tmp_path / "models")
    learner.recover()
    assert learner.wait(identifier)["status"] == "waiting_for_data"
    learner.close()
    store.close()


def test_ai_database_schema_compiles_for_sql_server(tmp_path):
    store = AIStore(url(tmp_path / "learning.sqlite3"))
    for table in [store.sessions, store.windows, store.models, store.jobs]:
        ddl = str(CreateTable(table).compile(dialect=mssql.dialect()))
        assert "CREATE TABLE ai_" in ddl
    store.close()


def test_api_database_collection_finish_and_no_label_game_prediction(tmp_path):
    database = url(tmp_path / "learning.sqlite3")
    missing = tmp_path / "missing.joblib"
    app = create_app(
        missing, database_url=database, personal_models_root=tmp_path / "models"
    )
    with TestClient(app) as client:
        client.put(
            "/settings",
            json={"player": {"player_id": "7", "height_cm": 180, "weight_kg": 75}},
        )
        for i in range(4):
            name = f"training-{i}"
            client.post(
                "/session/start", json={"session_id": name, "mode": "training"}
            ).raise_for_status()
            distance_m = 0
            for w in range(6):
                speed = 1 + w % 5
                start = w * 40
                samples = [
                    {
                        "timestamp_s": start + t,
                        "speed_kmh": speed * 3.6,
                        "total_distance_km": (distance_m + speed * t) / 1000,
                        "linear_acceleration_mps2": 0,
                        "x_m": 50,
                        "y_m": 34,
                        "gps_accuracy_m": 3,
                    }
                    for t in range(31)
                ]
                request = {
                    "player_id": "7",
                    "session_id": name,
                    "source": "sensor",
                    "samples": samples,
                }
                result = client.post("/analyze", json=request)
                assert result.status_code == 200, result.text
                assert result.json()["stored_window_id"] is not None
                report = {
                    "player_id": "7",
                    "session_id": name,
                    "sample_end_timestamp_s": start + 30,
                    "fatigue_0_10": speed * 1.5,
                }
                assert client.post("/reports", json=report).status_code == 200
                distance_m += speed * 40
            done = client.post(
                "/session/finish", json={"session_id": name, "completed": True}
            )
            assert done.status_code == 200, done.text
            app.state.learner.wait(done.json()["training_job_id"])
        version = client.get("/ai/players/7/learning").json()["active_model_version"]
        assert version is not None
        client.post(
            "/session/start", json={"session_id": "game", "mode": "inference"}
        ).raise_for_status()
        request["session_id"] = "game"
        # No feedback or fatigue answer is supplied in this game request.
        response = client.post("/analyze", json=request)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["fatigue_answer_required_for_prediction"] is False
        assert result["personal_model_version"] == version
        assert result["estimated_personal_fatigue_0_10"] is not None
        finished = client.post(
            "/session/finish", json={"session_id": "game", "completed": True}
        ).json()
        assert finished["training_job_id"] is None
        assert (
            client.get("/ai/players/7/learning").json()["eligible_labeled_windows"]
            == 24
        )
    restarted = create_app(
        missing, database_url=database, personal_models_root=tmp_path / "models"
    )
    with TestClient(restarted) as client:
        status = client.get("/ai/players/7/learning").json()
        assert status["active_model_version"] == version
        assert status["eligible_labeled_windows"] == 24


def test_measured_restart_abandons_only_current_training_and_starts_new_id(tmp_path):
    app = create_app(
        tmp_path / "missing.joblib",
        database_url=url(tmp_path / "learning.sqlite3"),
        personal_models_root=tmp_path / "models",
    )
    with TestClient(app) as c:
        c.put(
            "/settings",
            json={"player": {"player_id": "7", "height_cm": 180, "weight_kg": 75}},
        )
        c.post("/session/start", json={"session_id": "old", "mode": "training"})
        body = c.get("/demo").json()
        body.update(session_id="old", source="sensor")  # temporary fixture only
        c.post("/analyze", json=body).raise_for_status()
        c.post(
            "/reports",
            json={
                "player_id": "7",
                "session_id": "old",
                "sample_end_timestamp_s": 30,
                "fatigue_0_10": 6,
            },
        ).raise_for_status()
        restarted = c.post(
            "/session/restart", json={"session_id": "old", "new_session_id": "new"}
        )
        assert restarted.status_code == 200, restarted.text
        assert app.state.session_id == "new" and app.state.session_mode == "training"
        assert app.state.ai_store.session("7", "old")["status"] == "abandoned"
        assert app.state.ai_store.training_snapshot("7")[0] == []
        assert (
            app.state.ai_store.status("7")["total_labeled_windows"] == 1
        )  # audit retained
        assert (
            c.post(
                "/session/finish", json={"session_id": "old", "completed": True}
            ).status_code
            == 409
        )
        body["session_id"] = "new"
        assert c.post("/analyze", json=body).status_code == 200
