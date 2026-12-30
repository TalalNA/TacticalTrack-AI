import json

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tacticaltrack.api import create_app
from tacticaltrack.data import generate_demo, prepare
from tacticaltrack.features import FEATURE_NAMES, Measurement, extract_model_features
from tacticaltrack.training import train


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("demo")
    source = generate_demo(folder)
    features = folder / "features.csv"
    prepare(source, features)
    model = folder / "model.joblib"
    report = train(features, model, data_kind="synthetic")
    request = json.loads((folder / "request.json").read_text())
    return folder, features, model, report, request


def test_prepare_uses_same_feature_definition_as_inference(trained):
    _, features, _, _, request = trained
    first = pd.read_csv(features).iloc[0]
    expected = extract_model_features(
        [Measurement(**p) for p in request["samples"]], 180, 75
    )
    for name in FEATURE_NAMES:
        assert first[name] == pytest.approx(expected[name])


def test_players_do_not_leak_between_train_and_test(trained):
    _, _, model, report, _ = trained
    assert report["split_by"] == "session"
    assert set(report["train_groups"]).isdisjoint(report["test_groups"])
    assert report["train_rows"] > 0 and report["test_rows"] > 0
    assert len(report["confusion_matrix"]) == 3
    assert model.with_suffix(".metrics.json").exists()


def test_api_returns_model_prediction_and_demo_provenance(trained):
    _, _, model, _, request = trained
    with TestClient(create_app(model)) as client:
        client.put(
            "/settings",
            json={"player": {"player_id": "1", "height_cm": 180, "weight_kg": 75}},
        )
        assert client.get("/health").json()["status"] == "ready"
        response = client.post("/predict", json=request)
        assert response.status_code == 200
        result = response.json()
        assert result["demo_only"] is True
        assert result["data_kind"] == "synthetic"
        assert result["player_id"] == request["player_id"]
        artifact = joblib.load(model)
        prediction = artifact["model"].predict(
            pd.DataFrame([result["features"]], columns=FEATURE_NAMES)
        )[0]
        assert result["fatigue"] == prediction
        second_request = {**request, "player_id": "another-player"}
        assert client.post("/predict", json=second_request).status_code == 409


def test_api_rejects_invalid_windows_and_missing_fields(trained):
    _, _, model, _, request = trained
    with TestClient(create_app(model)) as client:
        client.put(
            "/settings",
            json={"player": {"player_id": "1", "height_cm": 180, "weight_kg": 75}},
        )
        short = {**request, "samples": request["samples"][:5]}
        assert client.post("/predict", json=short).status_code == 422
        duplicate = {**request, "samples": [request["samples"][0], *request["samples"]]}
        assert client.post("/predict", json=duplicate).status_code == 422
        missing = {k: v for k, v in request.items() if k != "session_id"}
        assert client.post("/predict", json=missing).status_code == 422


def test_missing_model_does_not_fabricate_fatigue(tmp_path, trained):
    with TestClient(create_app(tmp_path / "missing.joblib")) as client:
        assert client.get("/health").json()["model_loaded"] is False
        assert client.post("/predict", json=trained[-1]).status_code == 503


def test_synthetic_data_cannot_be_marked_real(trained, tmp_path):
    with pytest.raises(ValueError, match="provenance"):
        train(trained[1], tmp_path / "bad.joblib", data_kind="real")


def test_svm_training_and_inference(trained, tmp_path):
    model = tmp_path / "svm.joblib"
    train(trained[1], model, data_kind="synthetic", algorithm="svm")
    with TestClient(create_app(model)) as client:
        client.put(
            "/settings",
            json={"player": {"player_id": "1", "height_cm": 180, "weight_kg": 75}},
        )
        assert client.post("/predict", json=trained[-1]).status_code == 200


def test_incompatible_artifact_is_rejected(trained, tmp_path):
    artifact = joblib.load(trained[2])
    artifact["metadata"]["feature_version"] = -1
    path = tmp_path / "incompatible.joblib"
    joblib.dump(artifact, path)
    with pytest.raises(RuntimeError, match="contract"):
        with TestClient(create_app(path)):
            pass


def test_prepare_skips_missing_data_and_mixed_labels(tmp_path):
    rows = [
        {
            "player_id": "1",
            "session_id": "s",
            "timestamp_s": t,
            "speed_mps": 1,
            "total_distance_m": t,
            "linear_acceleration_mps2": 0,
            "height_cm": 180,
            "weight_kg": 75,
            "label": "Normal" if t < 35 else "High",
        }
        for t in range(91)
    ]
    source = tmp_path / "telemetry.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    assert prepare(source, tmp_path / "features.csv") == 2
    broken = [row for row in rows[:31] if not 10 <= row["timestamp_s"] <= 15]
    pd.DataFrame(broken).to_csv(source, index=False)
    with pytest.raises(ValueError, match="No valid windows"):
        prepare(source, tmp_path / "invalid.csv")
