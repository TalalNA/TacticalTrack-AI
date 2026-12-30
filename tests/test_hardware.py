import io
import zipfile

import httpx
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tacticaltrack.api import create_app
from tacticaltrack.hardware import MOTION_FEATURES, motion_features
from tacticaltrack.public_data import RangeReader
from tacticaltrack.regression import predict_report, train_report_model


def test_acceleration_and_braking_are_distinct_model_features():
    t = np.arange(13)
    v = np.array([0, 3, 6, 3, 0, 3, 6, 3, 0, 3, 6, 3, 0])
    features = motion_features(t, v, acceleration=np.r_[0, np.diff(v)])
    assert features["distance_from_speed_m"] == pytest.approx(36)
    assert features["peak_acceleration_mps2"] == 3
    assert features["peak_deceleration_mps2"] == 3
    assert features["high_acceleration_ratio"] == 0.5
    assert features["high_deceleration_ratio"] == 0.5
    assert features["acceleration_events"] == 3
    assert features["deceleration_events"] == 3
    assert features["starts"] == 3
    assert features["stops"] == 3
    assert features["imu_peak_deceleration_mps2"] == 3
    assert features["position_path_m"] is None  # unavailable is not a made-up zero


def test_position_geometry_distinguishes_out_and_back_from_straight_run():
    t = np.arange(21)
    straight = motion_features(t, np.full(21, 3), x=t * 3, y=np.zeros(21))
    out_back = motion_features(
        t, np.full(21, 3), x=np.minimum(t, 20 - t) * 3, y=np.zeros(21)
    )
    assert straight["path_efficiency"] == 1
    assert straight["turns_over_45_deg"] == 0
    assert out_back["position_path_m"] == 60
    assert out_back["net_displacement_m"] == 0
    assert out_back["path_efficiency"] == 0
    assert out_back["turns_over_45_deg"] == 1


def test_missing_motion_is_not_counted_as_rest():
    with pytest.raises(ValueError, match="coverage"):
        motion_features([0, 1, 2, 20, 21, 22], [1, 1, 1, 1, 1, 1])


def test_bounded_remote_zip_matches_original_member_and_rejects_full_download():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("sample.txt", b"some real bytes" * 100)
    content = buffer.getvalue()

    def handler(request):
        start, end = map(
            int, request.headers["range"].removeprefix("bytes=").split("-")
        )
        return httpx.Response(
            206,
            headers={"content-range": f"bytes {start}-{end}/{len(content)}"},
            content=content[start : end + 1],
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        reader = RangeReader(
            client, "https://example.invalid/archive.zip", len(content)
        )
        with zipfile.ZipFile(reader) as archive:
            entry = archive.getinfo("sample.txt")
        assert reader.member(entry) == b"some real bytes" * 100
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=content))
    ) as client:
        with pytest.raises(ValueError, match="honor"):
            RangeReader(
                client, "https://example.invalid/archive.zip", len(content)
            ).read_range(0, 5)


def report_rows():
    rows = []
    for session in range(8):
        for window in range(6):
            speed = 1 + (session + window) % 5
            features = motion_features(np.arange(31), np.full(31, speed))
            rows.append(
                {
                    "player_id": "7",
                    "session_id": f"session-{session}",
                    "source": "sensor",
                    "fatigue_0_10": float(speed * 1.5),
                    "height_cm": 180,
                    "weight_kg": 75,
                    **features,
                }
            )
    return rows


def test_report_model_learns_from_hardware_without_using_target_as_input(tmp_path):
    table = tmp_path / "reports.csv"
    pd.DataFrame(report_rows()).to_csv(table, index=False)
    artifact_path = tmp_path / "personal.joblib"
    report = train_report_model(table, artifact_path, task="window_fatigue")
    assert set(report["train_groups"]).isdisjoint(report["test_groups"])
    assert report["split_by"] == "later_session_in_input_order"
    assert "fatigue_0_10" not in report["feature_names"]
    assert set(MOTION_FEATURES).issubset(report["feature_names"])
    assert "peak_deceleration_mps2" in report["feature_names"]
    assert "imu_mean_abs_acceleration_mps2" in report["excluded_unavailable_features"]
    artifact = joblib.load(artifact_path)
    value = predict_report(artifact, report_rows()[0])
    assert 0 <= value <= 10
    assert report["mae_0_10"] < report["mean_baseline_mae_0_10"]
    with pytest.raises(ValueError, match="unavailable"):
        predict_report(artifact, {})


def test_synthetic_reports_are_rejected_for_real_report_training(tmp_path):
    table = tmp_path / "fake.csv"
    rows = report_rows()
    for row in rows:
        row["source"] = "synthetic"
    pd.DataFrame(rows).to_csv(table, index=False)
    with pytest.raises(ValueError, match="actual sensor"):
        train_report_model(table, tmp_path / "model.joblib", task="window_fatigue")


def test_player_report_is_paired_with_current_measured_window_and_replay_rejected(
    tmp_path,
):
    path = tmp_path / "reports.csv"
    with TestClient(
        create_app(tmp_path / "missing.joblib", reports_path=path)
    ) as client:
        client.put(
            "/settings",
            json={"player": {"player_id": "7", "height_cm": 180, "weight_kg": 75}},
        )
        client.post("/session/start", json={"session_id": "s"})
        request = client.get("/demo").json()
        request.update(
            session_id="s", source="sensor"
        )  # fixtures only, never recorded as real project data
        assert client.post("/analyze", json=request).status_code == 200
        report = {
            "player_id": "7",
            "session_id": "s",
            "sample_end_timestamp_s": 30,
            "fatigue_0_10": 8,
        }
        assert (
            client.post(
                "/reports", json={**report, "sample_end_timestamp_s": 20}
            ).status_code
            == 409
        )
        assert client.post("/reports", json=report).status_code == 200
        assert client.post("/reports", json=report).status_code == 409
        frame = pd.read_csv(path)
        assert frame.fatigue_0_10.iloc[0] == 8
        assert frame.peak_deceleration_mps2.notna().all()
        assert frame.mean_speed_mps.notna().all()
        # Retrying the active ID preserves its measured history. A different
        # telemetry source must use a new session, not erase that history.
        client.post("/session/start", json={"session_id": "synthetic"})
        request.update(session_id="synthetic", source="synthetic")
        assert client.post("/analyze", json=request).status_code == 200
        assert (
            client.post(
                "/reports", json={**report, "session_id": "synthetic"}
            ).status_code
            == 422
        )


def test_completed_session_model_and_local_session_report_use_whole_history(tmp_path):
    class SessionModel:
        def predict(self, frame):
            assert frame.duration_s.iloc[0] == 600
            assert frame.peak_deceleration_mps2.iloc[0] >= 0
            return [6.5]

    app = create_app(
        tmp_path / "missing.joblib", session_reports_path=tmp_path / "sessions.csv"
    )
    with TestClient(app) as client:
        app.state.public_model = {
            "model": SessionModel(),
            "metadata": {
                "feature_names": MOTION_FEATURES,
                "beats_mean_baseline": False,
                "provenance": {"source": "unit_test_stub"},
            },
        }
        client.put(
            "/settings",
            json={"player": {"player_id": "7", "height_cm": 180, "weight_kg": 75}},
        )
        client.post("/session/start", json={"session_id": "s"})
        samples = [
            {
                "timestamp_s": t,
                "speed_kmh": 18,
                "total_distance_km": t * 0.005,
                "linear_acceleration_mps2": 0,
                "x_m": 50,
                "y_m": 34,
                "gps_accuracy_m": 3,
            }
            for t in range(601)
        ]
        request = {
            "player_id": "7",
            "session_id": "s",
            "source": "sensor",
            "samples": samples[:31],
        }
        assert client.post("/analyze", json=request).status_code == 200
        body = {"session_id": "s", "completed": True}
        assert client.post("/session/exertion", json=body).status_code == 422
        request["samples"] = samples
        assert client.post("/analyze", json=request).status_code == 200
        result = client.post("/session/exertion", json=body)
        assert result.status_code == 200
        assert result.json()["instantaneous_fatigue"] is None
        assert result.json()["estimated_session_exertion_0_10"] == 6.5
        assert result.json()["beats_mean_baseline"] is False
        report = {**body, "session_rpe_0_10": 8}
        assert client.post("/session/report", json=report).status_code == 200
        assert client.post("/session/report", json=report).status_code == 409
        recorded = pd.read_csv(tmp_path / "sessions.csv")
        assert recorded.duration_s.iloc[0] == 600
        assert recorded.session_rpe_0_10.iloc[0] == 8


def test_api_personal_model_uses_hardware_vector_and_excludes_report_target(tmp_path):
    table = tmp_path / "reports.csv"
    model = tmp_path / "personal.joblib"
    pd.DataFrame(report_rows()).to_csv(table, index=False)
    train_report_model(table, model, task="window_fatigue")
    app = create_app(tmp_path / "missing.joblib", personal_model_path=model)
    with TestClient(app) as client:
        client.put(
            "/settings",
            json={"player": {"player_id": "7", "height_cm": 180, "weight_kg": 75}},
        )
        client.post("/session/start", json={"session_id": "s"})
        request = client.get("/demo").json()
        request.update(session_id="s", source="sensor")
        response = client.post("/analyze", json=request)
        assert response.status_code == 200
        result = response.json()
        assert result["fatigue_estimator"] == "personal_report_regressor"
        assert result["model_data_kind"] == "real"
        assert result["demo_only"] is False
        assert "peak_deceleration_mps2" in result["personal_model_inputs"]
        assert "fatigue_0_10" not in result["personal_model_inputs"]
        expected = predict_report(joblib.load(model), result["hardware_features"])
        assert result["estimated_personal_fatigue_0_10"] == pytest.approx(expected)


def test_isolated_impossible_gps_jump_does_not_poison_position_spread():
    t = np.arange(41)
    x = t.astype(float) * 2
    x[20] = 10_000_000
    f = motion_features(t, np.full(41, 2), x=x, y=np.zeros(41))
    assert f["position_spread_m"] < 30
    assert f["position_path_m"] < 100
    assert f["net_displacement_m"] == 80
