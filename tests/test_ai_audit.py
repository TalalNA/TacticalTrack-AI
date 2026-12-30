"""Independent numerical and leakage regressions; fixtures use temporary stores.

These checks establish software behavior, never accuracy on real athletes.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import update
from test_fatigue_models import public_fixture, records, sample
from test_hardware import report_rows
from test_personal_learning import add_session

from tacticaltrack.ai_store import AIStore
from tacticaltrack.coaching import PlayerProfile, Settings
from tacticaltrack.fatigue_models import (
    FatigueRegressor,
    algorithms,
    estimator,
    metrics,
    select_candidate,
    validate_public_artifact,
)
from tacticaltrack.hardware import features_from_track, motion_features
from tacticaltrack.numerics import validate_feature_values
from tacticaltrack.personal_learning import PersonalLearner
from tacticaltrack.regression import (
    predict_report,
    replay_public_evaluation,
    train_report_model,
)


class FixedPrediction:
    def __init__(self, values):
        self.values = values
        self.called = False

    def predict(self, frame):
        self.called = True
        return self.values


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_inputs_are_rejected_before_model_inference(value):
    model = FixedPrediction([3])
    artifact = {"model": model, "metadata": {"feature_names": ["mean_speed_mps"]}}
    with pytest.raises(ValueError, match="finite"):
        predict_report(artifact, {"mean_speed_mps": value})
    assert not model.called


@pytest.mark.parametrize("values", [[np.nan], [np.inf], [-np.inf], [], [[3]], [3, 4]])
def test_invalid_outputs_do_not_become_plausible_fatigue(values):
    artifact = {
        "model": FixedPrediction(values),
        "metadata": {"feature_names": ["mean_speed_mps"]},
    }
    with pytest.raises(ValueError, match="invalid prediction"):
        predict_report(artifact, {"mean_speed_mps": 2})


@pytest.mark.parametrize("algorithm", algorithms())
def test_invalid_shared_components_are_rejected_before_clipping(algorithm):
    frame = records("7")
    names = ["mean_speed_mps"]
    model = FatigueRegressor(algorithm).fit(
        frame[names], frame.fatigue_0_10, groups=frame
    )
    model.base_ = FixedPrediction(np.full(len(frame), np.inf))
    with pytest.raises(ValueError, match="invalid prediction"):
        model.predict(frame[names])


@pytest.mark.parametrize(
    "truth,prediction",
    [
        ([1, 2], [1]),
        ([1, 2], [[1], [2]]),
        ([1, np.nan], [1, 2]),
        ([-1, 2], [1, 2]),
        ([1, 11], [1, 2]),
        ([1, 2], [1, np.inf]),
        ([1, 2], [-1, 2]),
        ([1, 2], [1, 11]),
    ],
)
def test_metrics_reject_broadcasting_nonfinite_and_out_of_range_scores(
    truth, prediction
):
    frame = pd.DataFrame({"player_id": ["7", "7"], "session_id": ["a", "b"]})
    with pytest.raises(ValueError, match="aligned finite"):
        metrics(truth, prediction, frame)


def test_metrics_have_known_session_balanced_answers():
    frame = pd.DataFrame({"player_id": ["7"] * 4, "session_id": ["a", "a", "a", "b"]})
    score = metrics([8, 8, 8, 2], [6, 8, 10, 3], frame)
    assert score["mae_0_10"] == pytest.approx(7 / 6)
    assert score["rmse_0_10"] == pytest.approx(np.sqrt(11 / 6))
    assert score["bias_0_10"] == pytest.approx(0.5)
    assert score["within_one_point_fraction"] == pytest.approx(2 / 3)
    assert score["high_fatigue_underestimated_by_over_one_fraction"] == pytest.approx(
        1 / 3
    )


def test_offline_feature_selection_cannot_use_test_sensor_availability(tmp_path):
    frame = pd.DataFrame(report_rows())
    frame["imu_acceleration_rms_mps2"] = 1.0
    # The last two chronological sessions are held out. Earlier rows have IMU.
    frame.loc[
        frame.session_id.isin(["session-6", "session-7"]), "imu_acceleration_rms_mps2"
    ] = np.nan
    source = tmp_path / "reports.csv"
    frame.to_csv(source, index=False)
    destination = tmp_path / "personal.joblib"
    with pytest.raises(ValueError, match="Held-out"):
        train_report_model(source, destination, task="window_fatigue")
    assert not destination.exists()


def test_whole_session_duplicates_are_not_independent_examples(tmp_path):
    frame = pd.DataFrame(report_rows()).rename(
        columns={"fatigue_0_10": "session_rpe_0_10"}
    )
    source = tmp_path / "sessions.csv"
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError, match="one independent report"):
        train_report_model(source, tmp_path / "public.joblib", task="session_exertion")


@pytest.mark.parametrize(
    "key", ["fatigue_0_10", "player_id", "label_available_at", "session_completed_at"]
)
def test_features_cannot_inject_targets_or_evaluation_metadata(tmp_path, key):
    store = AIStore(f"sqlite:///{tmp_path / 'learning.sqlite3'}")
    try:
        with pytest.raises(ValueError, match="cannot contain"):
            store.record_window(
                player_id="7",
                session_id="a",
                mode="training",
                profile={},
                timestamp_s=30,
                features={key: 8},
                samples=[],
            )
        assert store.status("7")["saved_windows"] == 0
    finally:
        store.close()


def test_legacy_feature_json_cannot_override_authoritative_labels(tmp_path):
    store = AIStore(f"sqlite:///{tmp_path / 'learning.sqlite3'}")
    try:
        add_session(store, "7", "a")
        with store.engine.begin() as connection:
            connection.execute(
                update(store.windows).values(
                    features_json=json.dumps(
                        {
                            "fatigue_0_10": 99,
                            "player_id": "wrong",
                            "label_available_at": "1900",
                        }
                    )
                )
            )
        rows, _ = store.training_snapshot("7")
        assert all(r["player_id"] == "7" and 0 <= r["fatigue_0_10"] <= 10 for r in rows)
        assert all(r["label_available_at"] != "1900" for r in rows)
    finally:
        store.close()


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, -1, 11])
def test_store_rejects_invalid_predictions(tmp_path, value):
    store = AIStore(f"sqlite:///{tmp_path / 'learning.sqlite3'}")
    try:
        with pytest.raises(ValueError, match="predictions"):
            store.record_window(
                player_id="7",
                session_id="a",
                mode="training",
                profile={},
                timestamp_s=30,
                features={},
                samples=[],
                prediction=value,
            )
    finally:
        store.close()


def test_changed_donors_cannot_reuse_a_rejected_outer_holdout(tmp_path, monkeypatch):
    import tacticaltrack.fatigue_models as module

    monkeypatch.setattr(module, "algorithms", lambda: ["random_forest"])
    store = AIStore(f"sqlite:///{tmp_path / 'learning.sqlite3'}")
    learner = PersonalLearner(store, tmp_path / "models")
    try:
        for i in range(4):
            add_session(store, "7", f"s-{i}")
        # Simulate a recorded rejection of the latest session, without changing
        # the target data. A population update must not make that test fresh.
        rows, _ = store.training_snapshot("7")
        cutoff = rows[-1]["session_started_at"]
        store.save_model(
            player_id="7",
            version="rejected-test",
            status="rejected",
            artifact_path=None,
            dataset_hash="old-snapshot",
            metadata={"evaluation_cutoff_utc": cutoff},
        )
        add_session(store, "donor", "new-population-data")
        assert learner.train_player("7")["status"] == "waiting_for_new_session"
        # A genuinely later target session restores an independent evaluation.
        add_session(store, "7", "new-target-data")
        result = learner.train_player("7")
        assert result["status"] in {"activated", "rejected"}
        assert result["evaluation"]["evaluation_unseen_session_ids"] == [
            "new-target-data"
        ]
    finally:
        learner.close()
        store.close()


@pytest.mark.skipif(
    "xgboost" not in algorithms(), reason="Optional XGBoost not installed"
)
def test_xgboost_competes_round_trips_and_preserves_prediction_scale(tmp_path):
    frame = records("7")
    spec, report = select_candidate(frame.iloc[:24], pd.DataFrame())
    assert any(
        r["candidate"].startswith("xgboost/") and r["status"] == "evaluated"
        for r in report["candidate_results"]
    )
    assert spec[0] in algorithms()
    model = estimator("xgboost").fit(frame[["mean_speed_mps"]], frame.fatigue_0_10)
    artifact = {"model": model, "metadata": {"feature_names": ["mean_speed_mps"]}}
    path = tmp_path / "xgboost.joblib"
    joblib.dump(artifact, path)
    features = {"mean_speed_mps": 2.0}
    assert predict_report(joblib.load(path), features) == pytest.approx(
        predict_report(artifact, features)
    )


def test_rolling_features_validate_before_discarding_old_samples():
    profile = PlayerProfile(player_id="7", height_cm=180, weight_kg=75)
    with pytest.raises(ValueError, match="samples"):
        features_from_track([], profile)
    points = [sample(t, 2) for t in range(61)]
    # These duplicate old timestamps would disappear from the last 30 seconds.
    with pytest.raises(ValueError, match="strictly increasing"):
        features_from_track([points[0], *points], profile)


def test_motion_shape_errors_cannot_broadcast_into_fabricated_features():
    with pytest.raises(ValueError, match="synchronized"):
        motion_features(np.arange(31).reshape(-1, 1), np.ones((31, 1)))
    with pytest.raises(ValueError, match="quality flags"):
        motion_features(
            np.arange(31),
            np.ones(31),
            x=np.arange(31),
            y=np.zeros(31),
            position_valid=[True],
        )


def test_speed_units_distance_and_time_bins_agree_with_known_motion():
    points = [sample(t, 5) for t in range(31)]
    profile = PlayerProfile(player_id="7", height_cm=180, weight_kg=75)
    values = features_from_track(points, profile)
    assert values["mean_speed_mps"] == pytest.approx(5)
    assert values["distance_from_speed_m"] == pytest.approx(150)
    assert values["running_ratio"] == pytest.approx(1)
    assert sum(
        values[f"{name}_ratio"]
        for name in ["stationary", "walking", "jogging", "running", "sprinting"]
    ) == pytest.approx(1)


def test_three_coach_targets_cannot_require_more_than_available_playing_time():
    settings = {
        "player": {"player_id": "7", "height_cm": 180, "weight_kg": 75},
        "assignment": {
            "instructions": [
                {
                    "instruction_id": str(i),
                    "instruction": "Use this lane",
                    "objective": "maintain_width",
                    "target_occupancy_percent": 40,
                    "target_zone": {
                        "x_min_m": 0,
                        "x_max_m": 105,
                        "y_min_m": i * 20,
                        "y_max_m": i * 20 + 10,
                    },
                }
                for i in range(3)
            ]
        },
    }
    with pytest.raises(ValueError, match="incompatible occupancy"):
        Settings.model_validate(settings)
    for goal in settings["assignment"]["instructions"]:
        goal["target_occupancy_percent"] = 30
    Settings.model_validate(settings)
    # A goal about another phase does not consume this phase's denominator.
    for i, goal in enumerate(settings["assignment"]["instructions"]):
        goal["target_occupancy_percent"] = 100
        goal["phase"] = ["in_possession", "out_of_possession", "attacking_transition"][
            i
        ]
    Settings.model_validate(settings)


def test_invalid_candidate_predictions_are_rejected_during_selection(monkeypatch):
    import tacticaltrack.fatigue_models as module

    class BrokenEstimator:
        def fit(self, *args, **kwargs):
            return self

        def predict(self, frame):
            return np.full(len(frame), np.inf)

    original = module.estimator
    monkeypatch.setattr(module, "algorithms", lambda: ["random_forest", "broken"])
    monkeypatch.setattr(
        module,
        "estimator",
        lambda name: BrokenEstimator() if name == "broken" else original(name),
    )
    selected, report = select_candidate(records("7").iloc[:24], pd.DataFrame())
    assert selected[0] == "random_forest"
    bad = next(
        r for r in report["candidate_results"] if r["candidate"].startswith("broken/")
    )
    assert bad["status"] == "unavailable"
    assert "invalid prediction" in bad["reason"]


def test_public_replay_preserves_leading_zeros_in_player_ids(tmp_path):
    source = tmp_path / "public.csv"
    pd.DataFrame(
        {
            "player_id": ["007"],
            "session_id": ["001"],
            "mean_speed_mps": [2],
            "session_rpe_0_10": [4],
        }
    ).to_csv(source, index=False)
    artifact = {
        "model": FixedPrediction([3]),
        "metadata": {
            "task": "session_exertion",
            "split_by": "player",
            "train_groups": ["008"],
            "test_groups": ["007"],
            "feature_names": ["mean_speed_mps"],
            "test_rows": 1,
            "mae_0_10": 1,
            "mean_baseline_mae_0_10": 2,
        },
    }
    result = replay_public_evaluation(artifact, source)
    assert result["status"] == "passed"
    assert result["predictions"][0]["session_id"] == "001"


@pytest.mark.parametrize(
    "changes",
    [
        {"mean_speed_mps": -1},
        {"walking_ratio": 1.2},
        {"walking_ratio": 0.2},
        {"path_efficiency": 2},
    ],
)
def test_physically_invalid_feature_vectors_are_rejected(changes):
    row = motion_features(np.arange(31), np.ones(31))
    row.update(changes)
    frame = pd.DataFrame([{k: v for k, v in row.items() if v is not None}])
    with pytest.raises(ValueError):
        validate_feature_values(frame)


def test_randomized_motion_obeys_units_integration_and_probability_invariants():
    from scipy.integrate import trapezoid

    rng = np.random.default_rng(42)
    bins = [
        "stationary_ratio",
        "walking_ratio",
        "jogging_ratio",
        "running_ratio",
        "sprinting_ratio",
    ]
    for _ in range(250):
        t = np.r_[0, np.cumsum(rng.uniform(0.05, 1.8, 60))]
        v = rng.uniform(0, 15, len(t))
        features = motion_features(t, v)
        assert all(
            np.isfinite(value) for value in features.values() if value is not None
        )
        assert sum(features[name] for name in bins) == pytest.approx(1)
        assert features["distance_from_speed_m"] == pytest.approx(trapezoid(v, t))
        assert 0 <= features["mean_speed_mps"] <= 15
        assert features["peak_acceleration_mps2"] >= 0
        assert features["peak_deceleration_mps2"] >= 0


@pytest.mark.parametrize("timestamp", [None, "invalid", "2026-01-01T00:00:00"])
def test_public_transfer_needs_a_known_timezone_aware_availability(timestamp):
    artifact = public_fixture()
    artifact["metadata"]["trained_at_utc"] = timestamp
    with pytest.raises(ValueError, match="timezone-aware"):
        validate_public_artifact(artifact)


def test_public_cutoff_compares_instants_not_timezone_strings(monkeypatch):
    import tacticaltrack.fatigue_models as module

    monkeypatch.setattr(module, "algorithms", lambda: ["random_forest"])
    artifact = public_fixture()
    # Inner test starts Jan 12 at 10:00 UTC. This artifact became available
    # at 10:30 UTC, although its written local date is still January 11.
    artifact["metadata"]["trained_at_utc"] = "2026-01-11T23:30:00-11:00"
    _, report = select_candidate(records("7").iloc[:24], pd.DataFrame(), artifact)
    assert report["public_transfer_candidate_available"] is False
