import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from tacticaltrack.api import create_app
from tacticaltrack.coaching import (
    Assignment,
    Feedback,
    Policy,
    Settings,
    TrackSample,
    positioning,
    suggest,
)


def config():
    return Settings(player={"player_id": "7", "height_cm": 180, "weight_kg": 75})


def points(x=50, y=12, accuracy=3, duration=30):
    return [
        TrackSample(
            timestamp_s=t,
            speed_kmh=18,
            total_distance_km=t * 0.005,
            linear_acceleration_mps2=0,
            x_m=x,
            y_m=y,
            gps_accuracy_m=accuracy,
        )
        for t in range(duration + 1)
    ]


def test_heatmap_time_not_packet_count_and_zone():
    samples = points()
    result = positioning(samples, Assignment(), Policy())
    assert sum(map(sum, result["heatmap_seconds"])) == 30
    assert result["definitely_in_zone_percent"] == 100
    assert result["position_coverage_percent"] == 100
    samples.insert(1, samples[0].model_copy(update={"timestamp_s": 0.5}))
    assert positioning(samples, Assignment(), Policy()) == result


def test_unknown_gps_and_boundary_uncertainty_do_not_trigger_drift():
    spatial = positioning(points(accuracy=None), Assignment(), Policy())
    assert not spatial["sufficient_quality"]
    assert spatial["definitely_in_zone_percent"] is None
    boundary = positioning(points(x=40), Assignment(), Policy())
    assert boundary["boundary_uncertain_percent"] == 100
    actions = suggest(config(), Feedback(), boundary, "Normal", False, False)
    assert "return_to_zone" not in [a["code"] for a in actions]


def test_long_missing_gap_reduces_position_coverage():
    samples = points(duration=10) + [
        p.model_copy(update={"timestamp_s": p.timestamp_s + 100})
        for p in points(duration=10)
    ]
    spatial = positioning(samples, Assignment(), Policy())
    assert spatial["position_coverage_percent"] < 20
    assert not spatial["sufficient_quality"]


def test_only_definite_drift_triggers_return_to_zone():
    spatial = positioning(points(x=10), Assignment(), Policy())
    actions = suggest(config(), Feedback(), spatial, "Normal", False, False)
    assert "return_to_zone" in [a["code"] for a in actions]


def test_substitution_requires_multiple_signals_and_recovery():
    f = Feedback(
        rpe_0_10=9,
        response_to_instructions="poor",
        recovery_minutes=4,
        recovery_trend="not_improving",
        forward_lane="blocked",
    )
    actions = suggest(config(), f, {}, None, False, False)
    assert [a["code"] for a in actions] == ["consider_substitution"]
    improving = f.model_copy(update={"recovery_trend": "improving"})
    assert (
        suggest(config(), improving, {}, None, False, False)[0]["code"]
        == "reduce_load_and_check"
    )


def test_synthetic_fatigue_cannot_trigger_real_substitution():
    f = Feedback(
        response_to_instructions="poor",
        recovery_minutes=5,
        recovery_trend="not_improving",
    )
    actions = suggest(config(), f, {"sufficient_quality": False}, "High", True, True)
    assert "consider_substitution" not in [a["code"] for a in actions]
    assert actions[0]["code"] == "demo_only"


def test_safety_overrides_tactics_and_unresponsiveness_is_emergency():
    for f, expected in [
        (Feedback(unresponsive=True), "emergency"),
        (Feedback(pain_or_dizziness=True, forward_lane="blocked"), "stop_and_assess"),
    ]:
        actions = suggest(config(), f, {}, "Normal", False, True)
        assert len(actions) == 1 and actions[0]["code"] == expected


def test_blocked_lane_advice_requires_observed_context():
    spatial = positioning(points(), Assignment(), Policy())
    actions = suggest(
        config(), Feedback(forward_lane="blocked"), spatial, "Normal", False, False
    )
    assert "blocked_forward" in [a["code"] for a in actions]
    actions = suggest(config(), Feedback(), spatial, "Normal", False, False)
    assert "blocked_forward" not in [a["code"] for a in actions]


def test_invalid_target_zone_rejected():
    with pytest.raises(ValidationError):
        Assignment(x_min_m=70, x_max_m=40)


def test_single_player_api_units_history_and_persistence(tmp_path):
    model = tmp_path / "missing.joblib"
    store = tmp_path / "settings.json"
    with TestClient(create_app(model, store)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/methodology").status_code == 200
        assert (
            client.post("/session/start", json={"session_id": "s"}).status_code == 428
        )
        assert client.put("/settings", json=config().model_dump()).status_code == 200
        assert (
            client.post("/session/start", json={"session_id": "s"}).status_code == 200
        )
        request = {
            "player_id": "7",
            "session_id": "s",
            "source": "sensor",
            "samples": [p.model_dump() for p in points()],
        }
        response = client.post("/analyze", json=request)
        assert response.status_code == 200
        body = response.json()
        assert body["fatigue"] is None
        assert body["metrics"]["current_speed_kmh"] == pytest.approx(18)
        assert body["metrics"]["total_distance_km"] == pytest.approx(0.15)
        assert body["bmi_kg_m2"] == pytest.approx(23.15)
        assert body["injury_risk_probability"] is None
        assert client.post("/analyze", json=request).status_code == 409
        assert (
            client.post("/analyze", json={**request, "player_id": "8"}).status_code
            == 409
        )
        assert (
            client.post("/analyze", json={**request, "session_id": "other"}).status_code
            == 409
        )
        newer = [p.model_dump() for p in points(duration=31)[1:]]
        assert (
            client.post("/analyze", json={**request, "samples": newer}).status_code
            == 200
        )
        bad = [p.model_dump() for p in points(duration=32)[2:]]
        bad[0]["x_m"] = 80
        assert (
            client.post("/analyze", json={**request, "samples": bad}).status_code == 409
        )
        assert (
            client.post("/feedback", json={"unresponsive": True}).json()["suggestions"][
                0
            ]["code"]
            == "emergency"
        )
    with TestClient(create_app(model, store)) as client:
        assert client.get("/settings").json()["player"]["weight_kg"] == 75
        assert (
            client.post("/analyze", json=request).status_code == 409
        )  # session not persisted


def test_emergency_feedback_requires_neither_model_nor_saved_profile(tmp_path):
    with TestClient(create_app(tmp_path / "missing.joblib")) as client:
        response = client.post("/feedback", json={"unresponsive": True})
        assert response.status_code == 200
        assert response.json()["suggestions"][0]["code"] == "emergency"


def test_persistent_high_requires_elapsed_time_and_resets_after_gap(tmp_path):
    class HighModel:
        def predict(self, frame):
            return ["High"]

    app = create_app(tmp_path / "missing.joblib")
    with TestClient(app) as client:
        # Unit-test the policy with a deterministic stub, never a real model artifact.
        app.state.artifact = {"model": HighModel(), "metadata": {"data_kind": "real"}}
        client.put("/settings", json=config().model_dump())
        client.post("/session/start", json={"session_id": "s"})

        def submit(end):
            request = {
                "player_id": "7",
                "session_id": "s",
                "source": "sensor",
                "samples": [p.model_dump() for p in points(duration=end)[-31:]],
            }
            response = client.post("/analyze", json=request)
            assert response.status_code == 200
            return response.json()

        assert not submit(30)["persistent_high"]
        for end in range(40, 150, 10):
            assert not submit(end)["persistent_high"]
        assert submit(150)["persistent_high"]
        assert not submit(190)["persistent_high"]
