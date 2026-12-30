"""Forward-session evaluation and simple-model controls; only artificial fixtures."""

import joblib
import numpy as np
import pandas as pd
import pytest
from test_fatigue_models import records

from tacticaltrack.fatigue_models import (
    SessionScaler,
    fit_candidate,
    known_before,
    select_candidate,
    session_weights,
)
from tacticaltrack.hardware import motion_features
from tacticaltrack.regression import explain_report, predict_report


def only_local_algorithms(monkeypatch):
    import tacticaltrack.fatigue_models as module

    monkeypatch.setattr(module, "algorithms", lambda: ["random_forest", "ridge"])


def test_selection_uses_three_forward_sessions_without_mixing_a_fold(monkeypatch):
    only_local_algorithms(monkeypatch)
    frame = records("7", count=5)
    _, report = select_candidate(frame, pd.DataFrame())
    assert report["inner_fold_count"] == 3
    assert report["inner_all_validation_session_ids"] == ["s-2", "s-3", "s-4"]
    for index, fold in enumerate(report["inner_folds"], 2):
        assert fold["inner_training_session_ids"] == [f"s-{i}" for i in range(index)]
        assert fold["inner_validation_session_ids"] == [f"s-{index}"]
        assert set(fold["inner_training_session_ids"]).isdisjoint(
            fold["inner_validation_session_ids"]
        )
    for candidate in report["candidate_results"]:
        if candidate["status"] == "evaluated":
            assert len(candidate["fold_scores"]) == 3
            assert candidate["session_count"] == 3


def test_newer_answers_cannot_change_earlier_fold_results(monkeypatch):
    only_local_algorithms(monkeypatch)
    frame = records("7", count=5)
    _, before = select_candidate(frame, pd.DataFrame())
    frame.loc[frame.session_id == "s-4", "fatigue_0_10"] = (
        10 - frame.loc[frame.session_id == "s-4", "fatigue_0_10"]
    )
    _, after = select_candidate(frame, pd.DataFrame())
    for first, second in zip(before["candidate_results"], after["candidate_results"]):
        assert first["candidate"] == second["candidate"]
        assert first["fold_scores"][:2] == second["fold_scores"][:2]


def test_row_order_cannot_choose_the_validation_session(monkeypatch):
    only_local_algorithms(monkeypatch)
    frame = records("7", count=5)
    _, ordered = select_candidate(frame, pd.DataFrame())
    # Reorder whole session blocks, keeping windows inside each session fixed.
    shuffled = pd.concat(
        [frame.loc[frame.session_id == f"s-{i}"] for i in [4, 1, 3, 0, 2]]
    )
    _, reordered = select_candidate(shuffled, pd.DataFrame())
    assert ordered["inner_folds"] == reordered["inner_folds"]
    assert ordered["candidate_results"] == reordered["candidate_results"]


def test_linear_candidate_can_win_a_genuine_forward_linear_fixture(monkeypatch):
    only_local_algorithms(monkeypatch)
    frame = records("7", count=3)
    for index in frame.index:
        row = frame.loc[index]
        speed = (
            (0.5 + (index % 8) * 0.4)
            if row.session_id != "s-2"
            else (4 + (index % 8) * 0.2)
        )
        for name, value in motion_features(np.arange(31), np.full(31, speed)).items():
            frame.loc[index, name] = value
        frame.loc[index, "fatigue_0_10"] = 1 + speed * 0.9
    chosen, report = select_candidate(frame, pd.DataFrame())
    scores = {
        r["candidate"].split("/")[0]: r["mae_0_10"]
        for r in report["candidate_results"]
        if r["status"] == "evaluated"
    }
    assert scores["ridge"] < scores["random_forest"]
    assert chosen == ("ridge", False, False)


def test_ridge_scaling_uses_training_session_weights_and_explains_actual_output(
    tmp_path,
):
    frame = records("7")
    frame = pd.concat(
        [frame, frame.loc[frame.session_id == "s-0"]] * 2, ignore_index=True
    )
    columns = ["mean_speed_mps", "distance_from_speed_m"]
    model = fit_candidate(("ridge", False, False), frame, columns, pd.DataFrame(), None)
    weights = session_weights(frame)
    scaler = model.base_.named_steps["scale"]
    assert scaler.mean_ == pytest.approx(
        np.average(frame[columns], axis=0, weights=weights)
    )
    assert model.model_feature_importance_ == {}  # coefficients are not impurity scores
    artifact = {"model": model, "metadata": {"feature_names": columns}}
    features = frame.iloc[-1].to_dict()
    explanation = explain_report(artifact, features)
    detail = explanation["base_linear_explanation"]
    assert detail["intercept"] + sum(
        detail["contributions_0_10"].values()
    ) == pytest.approx(explanation["base_prediction"])
    assert detail["additivity_error"] < 1e-10
    assert detail["causal_interpretation"] is False and detail["is_shap"] is False
    assert explanation["prediction_0_10"] == pytest.approx(
        predict_report(artifact, features)
    )
    path = tmp_path / "ridge.joblib"
    joblib.dump(artifact, path)
    assert predict_report(joblib.load(path), features) == pytest.approx(
        predict_report(artifact, features)
    )


def test_scaling_refuses_broadcast_weights_or_feature_columns():
    with pytest.raises(ValueError, match="aligned"):
        SessionScaler().fit([[1, 2], [3, 4]], sample_weight=[1])
    scaler = SessionScaler().fit([[1, 2], [3, 4]], sample_weight=[1, 1])
    with pytest.raises(ValueError, match="match"):
        scaler.transform([[5]])


def test_as_of_filter_handles_timezone_offsets_and_equal_instants():
    frame = pd.DataFrame(
        {
            "session_completed_at": [
                "2026-01-11T23:30:00-11:00",
                "2026-01-12T10:00:00+00:00",
                "2026-01-12T09:00:00+00:00",
            ],
            "label_available_at": [
                "2026-01-11T23:30:00-11:00",
                "2026-01-12T10:00:00.000000+00:00",
                "2026-01-12T09:00:00+00:00",
            ],
        }
    )
    # First is later than cutoff despite its written local date; second equals
    # cutoff despite different decimal formatting. Neither was known before it.
    assert known_before(frame, "2026-01-12T10:00:00+00:00").index.tolist() == [2]


def test_forward_aggregation_weights_sessions_not_windows(monkeypatch):
    import tacticaltrack.fatigue_models as module

    def fake_single(prefix, donors, public_artifact, *, measured):
        index = int(prefix.session_id.iloc[-1].split("-")[-1]) - 2
        errors, sizes = [1, 3, 5], [4, 8, 40]
        score = {
            "candidate": "random_forest/personal/local_only",
            "status": "evaluated",
            "mae_0_10": errors[index],
            "rmse_0_10": errors[index],
            "within_one_point_fraction": 1 if index == 0 else 0,
            "bias_0_10": -errors[index],
            "high_fatigue_underestimated_by_over_one_fraction": 1 if index == 0 else 0,
            "high_fatigue_report_count": 2,
            "window_count": sizes[index],
            "session_count": 1,
        }
        return ("random_forest", False, False), {
            "candidate_results": [score],
            "inner_training_session_ids": prefix.session_id.unique().tolist()[:-1],
            "inner_validation_session_ids": [prefix.session_id.iloc[-1]],
            "inner_feature_names": ["mean_speed_mps"],
            "available_algorithms": ["random_forest"],
            "shared_candidates_available": False,
            "public_transfer_candidate_available": False,
        }

    monkeypatch.setattr(module, "_select_single_session", fake_single)
    _, report = select_candidate(records("7", count=5), pd.DataFrame())
    result = report["candidate_results"][0]
    assert result["mae_0_10"] == pytest.approx(3)
    assert result["rmse_0_10"] == pytest.approx(np.sqrt(35 / 3))
    assert result["high_fatigue_underestimated_by_over_one_fraction"] == pytest.approx(
        0.625
    )
    assert result["window_count"] == 52


def test_candidates_cannot_cherry_pick_only_their_successful_folds(monkeypatch):
    import tacticaltrack.fatigue_models as module

    only_local_algorithms(monkeypatch)
    original = module._select_single_session

    def one_unavailable(prefix, *args, **kwargs):
        spec, report = original(prefix, *args, **kwargs)
        if report["inner_validation_session_ids"] == ["s-2"]:
            for row in report["candidate_results"]:
                if row["candidate"].startswith("ridge/"):
                    row.update(
                        status="unavailable",
                        reason="Fixture missing input in this fold",
                    )
        return spec, report

    monkeypatch.setattr(module, "_select_single_session", one_unavailable)
    selected, report = select_candidate(records("7", count=5), pd.DataFrame())
    assert selected[0] == "random_forest"
    ridge = next(
        r for r in report["candidate_results"] if r["candidate"].startswith("ridge/")
    )
    assert ridge["status"] == "unavailable"
    assert [r["status"] for r in ridge["fold_scores"]] == [
        "unavailable",
        "evaluated",
        "evaluated",
    ]


def test_delayed_labels_do_not_block_other_eligible_forward_folds(monkeypatch):
    only_local_algorithms(monkeypatch)
    frame = records("7", count=5)
    frame.loc[frame.session_id.isin(["s-0", "s-1"]), "label_available_at"] = (
        "2026-01-12T12:00:00+00:00"
    )
    _, report = select_candidate(frame, pd.DataFrame())
    assert report["inner_all_validation_session_ids"] == ["s-3", "s-4"]
    assert report["unavailable_inner_folds"][0]["validation_session_id"] == "s-2"


def test_scaler_preserves_old_saved_state_without_sklearn_metadata(tmp_path):
    scaler = SessionScaler().fit([[1, 2], [3, 4]], sample_weight=[1, 1])
    del scaler.n_features_in_  # Prior artifacts stored mean_/scale_ only.
    path = tmp_path / "old-scaler.joblib"
    joblib.dump(scaler, path)
    assert joblib.load(path).transform([[3, 4]]) == pytest.approx(np.ones((1, 2)))


def test_scaler_rejects_swapped_feature_names_even_with_identical_shape():
    frame = pd.DataFrame({"speed": [1, 2], "distance": [30, 60]})
    scaler = SessionScaler().fit(frame, sample_weight=[1, 1])
    with pytest.raises(ValueError, match="names and order"):
        scaler.transform(frame[["distance", "speed"]])
