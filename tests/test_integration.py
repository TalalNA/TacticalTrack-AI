"""Integration fixtures are artificial and only enter temporary databases."""

import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest
import uvicorn
from fastapi.testclient import TestClient

from tacticaltrack.api import create_app
from tacticaltrack.client import AIClient, AIServiceError
from tacticaltrack.integration import create_integration_app


def profile(player="7"):
    return {"player": {"player_id": player, "height_cm": 180, "weight_kg": 75}}


def window(start=0):
    return {
        "samples": [
            {
                "timestamp_s": t,
                "speed_kmh": 7.2,
                "total_distance_km": t * 0.002,
                "linear_acceleration_mps2": 0,
                "x_m": 30 + t * 0.1,
                "y_m": 34,
                "gps_accuracy_m": 1,
            }
            for t in range(start, start + 31)
        ],
        "feedback": {"play_phase": "in_possession"},
    }


def configure(client, player="7", session="s", mode="training"):
    base = f"/v1/players/{player}"
    client.put(f"{base}/settings", json=profile(player)).raise_for_status()
    client.post(
        f"{base}/sessions", json={"session_id": session, "mode": mode}
    ).raise_for_status()
    return f"{base}/sessions/{session}"


def app_for(path):
    return create_integration_app(path, path / "missing-public.joblib")


def test_parallel_players_retries_coaching_reports_and_training(tmp_path):
    app = app_for(tmp_path / "integration")
    with TestClient(app) as client:
        paths = [configure(client, player) for player in ("7", "8")]
        with ThreadPoolExecutor(2) as pool:
            responses = list(
                pool.map(lambda p: client.post(f"{p}/windows", json=window()), paths)
            )
        for player, response in zip(("7", "8"), responses):
            response.raise_for_status()
            body = response.json()
            assert body["player_id"] == player
            assert body["telemetry_source"] == "sensor"
            assert body["estimated_personal_fatigue_0_10"] is None
            assert "tactical_advice" in body and "hardware_features" in body
            assert body["replayed"] is False
        replay = client.post(f"{paths[0]}/windows", json=window()).json()
        assert replay["replayed"] is True
        assert replay["stored_window_id"] == responses[0].json()["stored_window_id"]
        altered = deepcopy(window())
        altered["samples"][-1]["x_m"] += 1
        assert client.post(f"{paths[0]}/windows", json=altered).status_code == 409
        for player in ("7", "8"):
            assert (
                client.get(f"/v1/players/{player}/learning").json()["saved_windows"]
                == 1
            )
        for path in paths:
            client.post(
                f"{path}/reports",
                json={"sample_end_timestamp_s": 30, "fatigue_0_10": 4},
            ).raise_for_status()
            assert (
                client.post(
                    f"{path}/reports",
                    json={"sample_end_timestamp_s": 30, "fatigue_0_10": 4},
                ).status_code
                == 409
            )
            finish = client.post(f"{path}/finish")
            finish.raise_for_status()
            job = finish.json()["training_job_id"]
            assert app.state.learner.wait(job)["status"] == "waiting_for_data"
            assert (
                client.get(f"/v1/training-jobs/{job}").json()["status"]
                == "waiting_for_data"
            )
            assert client.post(f"{path}/finish").json()["status"] == "already_completed"
            assert client.post(f"{path}/windows", json=window()).status_code == 409
        assert (
            client.get("/v1/players/7/learning").json()["eligible_labeled_windows"] == 1
        )
        assert len(app.state.learner.futures) == 2


def test_console_changes_do_not_affect_backend_service(tmp_path):
    production = app_for(tmp_path / "integration")
    console = create_app(
        model_path=tmp_path / "missing.joblib",
        personal_model_path=tmp_path / "missing.joblib",
        public_model_path=tmp_path / "missing.joblib",
        settings_path=tmp_path / "console" / "settings.json",
        database_url=f"sqlite:///{tmp_path / 'console' / 'measured.sqlite3'}",
        personal_models_root=tmp_path / "console" / "models",
        demo_database_url=f"sqlite:///{tmp_path / 'console' / 'demo.sqlite3'}",
        demo_models_root=tmp_path / "console" / "demo-models",
    )
    with TestClient(production) as backend, TestClient(console) as testing:
        path = configure(backend)
        backend.post(f"{path}/windows", json=window()).raise_for_status()
        testing.put("/settings", json=profile()).raise_for_status()
        testing.post("/session/start", json={"session_id": "s"}).raise_for_status()
        testing.post(
            "/analyze",
            json={"player_id": "7", "session_id": "s", "source": "sensor", **window()},
        ).raise_for_status()
        testing.post(
            "/reports",
            json={
                "player_id": "7",
                "session_id": "s",
                "sample_end_timestamp_s": 30,
                "fatigue_0_10": 9,
            },
        ).raise_for_status()
        testing.put("/settings", json=profile("8")).raise_for_status()
        assert testing.get("/").status_code == 200
        assert (
            backend.get("/v1/players/7/settings").json()["player"]["player_id"] == "7"
        )
        status = backend.get("/v1/players/7/learning").json()
        assert status["saved_windows"] == 1 and status["total_labeled_windows"] == 0
        backend.post(f"{path}/windows", json=window(30)).raise_for_status()
        assert testing.get("/ai/players/7/learning").json()["saved_windows"] == 1
        # Production serves only the backend contract, never the test controls.
        for route in (
            "/",
            "/lab/checks",
            "/lab/scenarios",
            "/assets/learning.js",
            "/settings",
        ):
            assert backend.get(route).status_code == 404
        assert backend.get("/health/ready").json()["status"] == "ready"
        schema = backend.get("/openapi.json").json()
        assert "SensorWindow" in schema["components"]["schemas"]
        assert all(not p.startswith("/lab") for p in schema["paths"])


def test_contract_guards_settings_sessions_and_inference(tmp_path):
    with TestClient(app_for(tmp_path / "integration")) as client:
        assert (
            client.post("/v1/players/7/sessions", json={"session_id": "s"}).status_code
            == 428
        )
        assert client.put("/v1/players/8/settings", json=profile()).status_code == 422
        path = configure(client, mode="inference")
        first = client.post(f"{path}/windows", json=window())
        first.raise_for_status()
        # A repeated start/configuration must preserve accepted measurements.
        assert (
            client.post(
                "/v1/players/7/sessions", json={"session_id": "s", "mode": "inference"}
            ).json()["status"]
            == "already_active"
        )
        assert (
            client.put("/v1/players/7/settings", json=profile()).json()["session_reset"]
            is False
        )
        changed = profile()
        changed["player"]["weight_kg"] = 80
        assert client.put("/v1/players/7/settings", json=changed).status_code == 409
        assert (
            client.post(
                "/v1/players/7/sessions", json={"session_id": "different"}
            ).status_code
            == 409
        )
        assert (
            client.post(
                f"{path}/windows", json={**window(), "source": "synthetic"}
            ).status_code
            == 422
        )
        assert (
            client.post(
                f"{path}/reports",
                json={"sample_end_timestamp_s": 30, "fatigue_0_10": 3},
            ).status_code
            == 409
        )
        assert (
            client.post(f"{path}/restart", json={"new_session_id": "new"}).status_code
            == 409
        )
        finish = client.post(f"{path}/finish").json()
        assert finish["training_job_id"] is None
        assert (
            client.get("/v1/players/7/learning").json()["eligible_labeled_windows"] == 0
        )


def test_settings_persist_and_restart_cannot_silently_lose_history(tmp_path):
    root = tmp_path / "integration"
    with TestClient(app_for(root)) as client:
        path = configure(client)
        client.post(f"{path}/windows", json=window()).raise_for_status()
    with TestClient(app_for(root)) as client:
        assert client.get("/v1/players/7/settings").json()["player"]["weight_kg"] == 75
        assert client.get("/v1/players/7/learning").json()["saved_windows"] == 1
        assert (
            client.post("/v1/players/7/sessions", json={"session_id": "s"}).status_code
            == 409
        )
        client.post(
            "/v1/players/7/sessions", json={"session_id": "new"}
        ).raise_for_status()
        # Persisted measurements can be finalized without resuming their history.
        client.post("/v1/players/7/sessions/s/finish").raise_for_status()
        client.post(
            "/v1/players/7/sessions/new/windows", json=window()
        ).raise_for_status()


def test_training_restart_and_late_report(tmp_path):
    app = app_for(tmp_path / "integration")
    with TestClient(app) as client:
        path = configure(client)
        client.post(f"{path}/windows", json=window()).raise_for_status()
        client.post(
            f"{path}/restart", json={"new_session_id": "new"}
        ).raise_for_status()
        assert app.state.store.session("7", "s")["status"] == "abandoned"
        new = "/v1/players/7/sessions/new"
        client.post(f"{new}/windows", json=window()).raise_for_status()
        finish = client.post(f"{new}/finish").json()
        app.state.learner.wait(finish["training_job_id"])
        client.post(
            f"{new}/reports", json={"sample_end_timestamp_s": 30, "fatigue_0_10": 3}
        ).raise_for_status()
        assert app.state.store.status("7")["eligible_labeled_windows"] == 1


def test_rejects_storage_overlap_with_console(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "TACTICALTRACK_DATABASE_URL",
        f"sqlite:///{tmp_path / 'integration' / 'training.sqlite3'}",
    )
    with pytest.raises(ValueError, match="separate"):
        app_for(tmp_path / "integration")
    monkeypatch.setenv(
        "TACTICALTRACK_DATABASE_URL", f"sqlite:///{tmp_path / 'console.sqlite3'}"
    )
    monkeypatch.setenv(
        "TACTICALTRACK_DEMO_MODELS_ROOT", str(tmp_path / "integration" / "models")
    )
    with pytest.raises(ValueError, match="separate"):
        app_for(tmp_path / "integration")


def test_backend_client_over_actual_http(tmp_path):
    """Exercise network serialization and the handoff client against real Uvicorn."""
    app = app_for(tmp_path / "integration")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        thread.start()
        try:
            deadline = time.monotonic() + 15
            while (
                not server.started and thread.is_alive() and time.monotonic() < deadline
            ):
                threading.Event().wait(0.01)
            assert server.started, "Temporary integration service failed to start"
            client = AIClient(f"http://127.0.0.1:{sock.getsockname()[1]}")
            settings = profile()
            settings["assignment"] = {
                "role": "Right winger",
                "x_min_m": 40,
                "x_max_m": 80,
                "y_min_m": 0,
                "y_max_m": 15,
                "instructions": [
                    {
                        "instruction_id": "wide",
                        "instruction": "Stay wide",
                        "objective": "maintain_width",
                        "target_occupancy_percent": 70,
                    }
                ],
            }
            client.configure("7", settings)
            client.start("7", "s")
            result = client.analyze("7", "s", window()["samples"])
            goal = result["tactical_advice"]["goal_evaluations"][0]
            assert goal["status"] == "below_position_target"
            assert goal["target_occupancy_percent"] == 70
            client.report("7", "s", 30, 4)
            with pytest.raises(AIServiceError) as error:
                client.report("7", "s", 30, 4)
            assert error.value.status_code == 409
            job = client.finish("7", "s")["training_job_id"]
            app.state.learner.wait(job)
            assert client.job(job)["status"] == "waiting_for_data"
            assert client.learning("7")["eligible_labeled_windows"] == 1
        finally:
            server.should_exit = True
            thread.join(timeout=15)
            assert not thread.is_alive(), "Temporary server did not shut down"
