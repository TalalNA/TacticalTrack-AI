"""Demonstrations use isolated databases, never measured player labels."""

import pytest
from fastapi.testclient import TestClient

from tacticaltrack.ai_store import AIStore
from tacticaltrack.api import create_app
from tacticaltrack.demonstration import ManualControls, example_scenarios, make_samples
from tacticaltrack.hardware import features_from_track


def db(path):
    return f"sqlite:///{path}"


def test_four_example_sessions_vary_distance_independently_of_each_movement():
    batches = [example_scenarios(i, seed=123) for i in range(4)]
    assert all(len(batch) == 6 for batch in batches)
    assert batches == [example_scenarios(i, seed=123) for i in range(4)]
    for movement in range(6):
        group = [batch[movement] for batch in batches]
        assert {row["distance_before_km"] for row in group} == {0, 2, 5, 10}
        assert len({row["target_speed_kmh"] for row in group}) == 1
        assert len({row["fatigue_0_10"] for row in group}) == 4
        assert all(0 <= row["fatigue_0_10"] <= 10 for row in group)


def test_scenario_api_exposes_distance_assumptions_and_rejects_invalid_seed(tmp_path):
    app = create_app(tmp_path / "missing.joblib")
    with TestClient(app) as client:
        result = client.get("/lab/scenarios?seed=123&session_index=2")
        result.raise_for_status()
        assert result.json()["scenarios"] == example_scenarios(2, seed=123)
        assert result.json()["demo_assumptions"]["not_a_physiological_rule"] is True
        assert client.get("/lab/scenarios?seed=-1").status_code == 422
        assert client.get("/lab/scenarios?session_index=-1").status_code == 422


def test_database_origin_cannot_be_changed_or_models_mixed(tmp_path):
    store = AIStore(db(tmp_path / "measured.sqlite3"))
    with pytest.raises(ValueError, match="separate"):
        AIStore(db(tmp_path / "measured.sqlite3"), data_origin="demonstration")
    with pytest.raises(ValueError, match="demonstration model"):
        store.save_model(
            player_id="7",
            version="v",
            status="active",
            artifact_path=None,
            dataset_hash="x",
            metadata={"data_origin": "demonstration"},
        )
    store.close()


def test_manual_controls_generate_valid_speed_acceleration_braking_and_positions():
    samples = make_samples(
        ManualControls(
            target_speed_kmh=24, acceleration_mps2=2.5, deceleration_mps2=3, cycles=3
        )
    )
    assert len(samples) == 31
    assert all(0 <= p.x_m <= 105 and 0 <= p.y_m <= 68 for p in samples)
    assert all(
        b.total_distance_km >= a.total_distance_km for a, b in zip(samples, samples[1:])
    )
    from tacticaltrack.coaching import PlayerProfile

    f = features_from_track(
        samples, PlayerProfile(player_id="7", height_cm=180, weight_kg=75)
    )
    assert f["peak_acceleration_mps2"] > 0
    assert f["peak_deceleration_mps2"] > 0
    assert f["position_path_m"] is not None


def test_preview_distinguishes_sensor_changes_from_unused_model_inputs():
    """An old model can ignore prior distance; do not fabricate sensitivity."""
    import pandas as pd
    from sklearn.dummy import DummyRegressor

    from tacticaltrack.coaching import PlayerProfile
    from tacticaltrack.demonstration import evaluate

    model = DummyRegressor(strategy="constant", constant=5).fit(
        pd.DataFrame({"mean_speed_mps": [1.0, 3.0]}), [4, 6]
    )
    artifact = {
        "model": model,
        "metadata": {
            "feature_names": ["mean_speed_mps"],
            "model_version": "isolated-fixture",
            "training_feature_ranges": {"mean_speed_mps": {"min": 1.0, "max": 3.0}},
        },
    }

    class Learner:
        def active_artifact(self, player_id):
            return artifact

    profile = PlayerProfile(player_id="7", height_cm=180, weight_kg=75)
    before = evaluate(profile, make_samples(ManualControls()), Learner())
    after = evaluate(
        profile, make_samples(ManualControls(distance_before_km=5)), Learner()
    )
    assert before["feature_fingerprint"] != after["feature_fingerprint"]
    assert before["input_fingerprint"] == after["input_fingerprint"]
    assert before["prediction_0_10"] == after["prediction_0_10"] == 5
    assert after["recovery_inputs_used"] == []


def test_demo_training_prediction_and_cumulative_versions_stay_out_of_real_database(
    tmp_path,
):
    app = create_app(
        tmp_path / "missing.joblib",
        database_url=db(tmp_path / "measured.sqlite3"),
        personal_models_root=tmp_path / "real-models",
        demo_database_url=db(tmp_path / "demo.sqlite3"),
        demo_models_root=tmp_path / "demo-models",
    )
    p = {"player_id": "7", "height_cm": 180, "weight_kg": 75}
    examples = example_scenarios()
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/assets/learning.js").status_code == 200
        assert client.get("/assets/learning.css").status_code == 200
        assert client.get("/coach").status_code == 200
        low = {
            "player": p,
            "controls": {
                "target_speed_kmh": 6,
                "acceleration_mps2": 0.6,
                "deceleration_mps2": 0.7,
                "cycles": 1,
            },
        }
        assert client.post("/lab/preview", json=low).json()["prediction_0_10"] is None
        assert (
            client.post("/lab/preview", json={**low, "fatigue_0_10": 8}).status_code
            == 422
        )
        for session in range(4):
            for index, scenario in enumerate(examples):
                controls = {k: v for k, v in scenario.items() if k != "fatigue_0_10"}
                body = {
                    "player": p,
                    "controls": controls,
                    "session_id": f"demo-{session}",
                    "mode": "training",
                    "timestamp_offset_s": index * 40,
                    "fatigue_0_10": scenario["fatigue_0_10"],
                }
                response = client.post("/lab/windows", json=body)
                assert response.status_code == 200, response.text
            job = client.post(
                "/lab/sessions/finish",
                json={"player_id": "7", "session_id": f"demo-{session}"},
            ).json()
            result = app.state.lab.learner.wait(job["training_job_id"])
            assert result["status"] == (
                "waiting_for_data" if session < 3 else "activated"
            )
        history = client.get("/lab/players/7").json()
        assert history["completed_training_sessions"] == 4
        assert history["total_labeled_windows"] == 24
        assert history["active_model_metadata"]["data_origin"] == "demonstration"
        assert (
            history["active_model_metadata"]["provenance"]["label_source"]
            == "hypothetical_manual_answer"
        )
        version = history["active_model_version"]
        high = {
            "player": p,
            "controls": {
                "target_speed_kmh": 30,
                "acceleration_mps2": 3.5,
                "deceleration_mps2": 4,
                "cycles": 3,
            },
        }
        low_prediction = client.post("/lab/preview", json=low).json()
        high_prediction = client.post("/lab/preview", json=high).json()
        diagnostics = high_prediction["prediction_reliability"]
        assert diagnostics["available"] is True
        assert diagnostics["component_diagnostics_available"] is True
        assert diagnostics["calibrated_confidence"] is False
        assert (
            high_prediction["prediction_0_10"] - low_prediction["prediction_0_10"] > 3
        )
        assert (
            low_prediction["model_version"]
            == high_prediction["model_version"]
            == version
        )
        assert high_prediction["fatigue_answer_sent_to_predictor"] is False
        game = {**high, "session_id": "demo-game", "mode": "inference"}
        assert (
            client.post("/lab/windows", json={**game, "fatigue_0_10": 8}).status_code
            == 422
        )
        assert client.post("/lab/windows", json=game).status_code == 200
        assert (
            client.post(
                "/lab/sessions/finish",
                json={"player_id": "7", "session_id": "demo-game"},
            ).json()["training_job_id"]
            is None
        )
        history = client.get("/lab/players/7").json()
        assert history["total_labeled_windows"] == 24
        assert history["windows"][0]["reported_fatigue"] is None
        assert history["windows"][0]["predicted_fatigue"] is not None
        for index, scenario in enumerate(examples):
            client.post(
                "/lab/windows",
                json={
                    "player": p,
                    "controls": {
                        k: v for k, v in scenario.items() if k != "fatigue_0_10"
                    },
                    "session_id": "demo-4",
                    "mode": "training",
                    "timestamp_offset_s": index * 40,
                    "fatigue_0_10": scenario["fatigue_0_10"],
                },
            ).raise_for_status()
        job = client.post(
            "/lab/sessions/finish", json={"player_id": "7", "session_id": "demo-4"}
        ).json()
        assert (
            app.state.lab.learner.wait(job["training_job_id"])["status"] == "activated"
        )
        updated = client.get("/lab/players/7").json()
        assert updated["active_model_version"] != version
        assert updated["active_model_metadata"]["training_rows"] == 30
        assert updated["active_model_metadata"]["evaluation_unseen_session_ids"] == [
            "demo-4"
        ]
        assert client.get("/ai/players/7/history").json()["saved_windows"] == 0
        assert app.state.ai_store.active_model("7") is None
        assert (
            client.post(
                "/ai/preview", json={"player": p, "samples": low_prediction["samples"]}
            ).json()["prediction_0_10"]
            is None
        )


def test_demo_restart_keeps_experience_and_excludes_unfinished_session(tmp_path):
    app = create_app(
        tmp_path / "missing.joblib",
        demo_database_url=db(tmp_path / "demo.sqlite3"),
        demo_models_root=tmp_path / "models",
    )
    p = {"player_id": "7", "height_cm": 180, "weight_kg": 75}
    with TestClient(app) as c:
        scenarios = example_scenarios()
        for session in range(4):
            for i, scenario in enumerate(scenarios):
                c.post(
                    "/lab/windows",
                    json={
                        "player": p,
                        "controls": {
                            k: v for k, v in scenario.items() if k != "fatigue_0_10"
                        },
                        "mode": "training",
                        "session_id": f"d-{session}",
                        "timestamp_offset_s": i * 40,
                        "fatigue_0_10": scenario["fatigue_0_10"],
                    },
                ).raise_for_status()
            job = c.post(
                "/lab/sessions/finish",
                json={"player_id": "7", "session_id": f"d-{session}"},
            ).json()
            app.state.lab.learner.wait(job["training_job_id"])
        version = app.state.lab.store.active_model("7")["version"]
        controls = {
            "target_speed_kmh": 6,
            "acceleration_mps2": 1.5,
            "deceleration_mps2": 1.8,
            "cycles": 2,
        }
        low = c.post("/lab/preview", json={"player": p, "controls": controls}).json()
        high = c.post(
            "/lab/preview",
            json={"player": p, "controls": {**controls, "target_speed_kmh": 30}},
        ).json()
        assert high["prediction_0_10"] - low["prediction_0_10"] > 0.5  # one input only
        calculation = high["calculation"]
        ensemble = calculation["base_ensemble_explanation"]
        assert ensemble["components"][0]["n_estimators"] == 250
        assert [c["weight"] for c in ensemble["components"]] == [0.5, 0.5]
        components = ensemble["component_predictions_0_10"]
        assert 0.5 * components["random_forest"] + 0.5 * components[
            "linear_svr"
        ] == pytest.approx(high["prediction_0_10"])
        assert "0.5" in calculation["equation"]
        assert low["input_fingerprint"] != high["input_fingerprint"]
        assert "height_cm" in high["constant_training_inputs"]
        c.post(
            "/lab/windows",
            json={
                "player": p,
                "controls": controls,
                "mode": "training",
                "session_id": "unfinished",
                "fatigue_0_10": 9,
            },
        ).raise_for_status()
        response = c.post(
            "/lab/sessions/restart",
            json={
                "player_id": "7",
                "session_id": "unfinished",
                "new_session_id": "fresh",
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()["training_job_id"] is None
        assert app.state.lab.store.session("7", "unfinished")["status"] == "abandoned"
        assert len(app.state.lab.store.training_snapshot("7")[0]) == 24
        assert app.state.lab.store.active_model("7")["version"] == version
        assert (
            c.post(
                "/lab/sessions/finish",
                json={"player_id": "7", "session_id": "unfinished"},
            ).status_code
            == 409
        )
        # A completed session cannot be erased by the restart operation.
        assert (
            c.post(
                "/lab/sessions/restart",
                json={
                    "player_id": "7",
                    "session_id": "d-0",
                    "new_session_id": "another",
                },
            ).status_code
            == 409
        )
        assert (
            c.post(
                "/lab/windows",
                json={
                    "player": p,
                    "controls": controls,
                    "mode": "training",
                    "session_id": "fresh",
                    "fatigue_0_10": 3,
                },
            ).status_code
            == 200
        )


def test_manual_speed_cap_is_explicit_and_not_a_fake_prediction_adjustment(tmp_path):
    app = create_app(
        tmp_path / "missing.joblib",
        demo_database_url=db(tmp_path / "demo.sqlite3"),
        demo_models_root=tmp_path / "models",
    )
    p = {"player_id": "7", "height_cm": 180, "weight_kg": 75}
    with TestClient(app) as c:
        params = {"acceleration_mps2": 0.5, "deceleration_mps2": 0.5, "cycles": 6}
        a = c.post(
            "/lab/preview",
            json={"player": p, "controls": {**params, "target_speed_kmh": 24}},
        ).json()
        b = c.post(
            "/lab/preview",
            json={"player": p, "controls": {**params, "target_speed_kmh": 36}},
        ).json()
        assert a["requested_speed_capped"] and b["requested_speed_capped"]
        assert a["features"] == b["features"]
        assert a["prediction_0_10"] is None and b["prediction_0_10"] is None
