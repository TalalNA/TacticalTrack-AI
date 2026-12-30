"""Advisory flags preserve forecasts and never fabricate confidence."""

import numpy as np
import pytest
from test_rf_svr_blend import values

from tacticaltrack.fatigue_models import RandomForestSVRBlend
from tacticaltrack.regression import predict_report, predict_report_with_reliability


@pytest.fixture
def artifact():
    x, y, weights = values()
    return {
        "model": RandomForestSVRBlend().fit(x, y, sample_weight=weights),
        "metadata": {
            "feature_names": list(x.columns),
            "training_feature_ranges": {
                name: {"min": float(x[name].min()), "max": float(x[name].max())}
                for name in x
            },
        },
    }, x.iloc[0].to_dict()


def test_flags_expose_raw_clipping_and_disagreement_without_changing_score(
    artifact, monkeypatch
):
    saved, query = artifact
    model = saved["model"]
    monkeypatch.setattr(model.forest_, "predict", lambda z: np.full(len(z), -2.0))
    monkeypatch.setattr(model.linear_, "predict", lambda z: np.full(len(z), 8.0))
    query["speed"] = 20
    before = predict_report(saved, query)
    prediction, details = predict_report_with_reliability(saved, query)
    assert prediction == before == 4
    assert details["raw_component_predictions"] == {
        "random_forest": -2,
        "linear_svr": 8,
    }
    assert details["component_gap_0_10"] == 8
    assert details["clipped_components"] == ["random_forest"]
    assert details["outside_training_range"] == ["speed"]
    assert set(details["flags"]) == {
        "component_clipping",
        "component_disagreement",
        "outside_training_range",
    }
    assert details["calibrated_confidence"] is False


def test_exact_boundaries_and_gap_threshold_do_not_mean_clipping(artifact, monkeypatch):
    saved, query = artifact
    model = saved["model"]
    monkeypatch.setattr(model.forest_, "predict", lambda z: np.full(len(z), 10.0))
    monkeypatch.setattr(model.linear_, "predict", lambda z: np.full(len(z), 8.0))
    prediction, details = predict_report_with_reliability(saved, query)
    assert prediction == 9
    assert details["flags"] == []
    assert details["status"] == "no_diagnostic_flags"


@pytest.mark.parametrize(
    "ranges", [None, {}, {"speed": {"min": float("nan"), "max": 3}}, {"speed": None}]
)
def test_absent_or_invalid_ranges_remain_unknown(artifact, ranges):
    saved, query = artifact
    saved["metadata"]["training_feature_ranges"] = ranges
    value, details = predict_report_with_reliability(saved, query)
    assert value == predict_report(saved, query)
    assert "training_ranges_unavailable" in details["flags"]
    assert details["training_ranges_unavailable"] == list(query)


def test_missing_measurements_and_nonfinite_components_remain_unavailable(
    artifact, monkeypatch
):
    saved, query = artifact
    with pytest.raises(ValueError, match="unavailable"):
        predict_report_with_reliability(saved, {**query, "speed": None})
    monkeypatch.setattr(
        saved["model"].linear_, "predict", lambda z: np.full(len(z), np.inf)
    )
    with pytest.raises(ValueError, match="component"):
        predict_report_with_reliability(saved, query)


class LegacyScore:
    def predict(self, x):
        return np.full(len(x), 12.0)


def test_legacy_estimator_reports_clipping_and_unavailable_component_diagnostics():
    saved = {"model": LegacyScore(), "metadata": {"feature_names": ["speed"]}}
    value, details = predict_report_with_reliability(saved, {"speed": 1})
    assert value == 10
    assert details["raw_prediction"] == 12
    assert details["component_diagnostics_available"] is False
    assert details["flags"] == ["training_ranges_unavailable", "prediction_clipping"]
