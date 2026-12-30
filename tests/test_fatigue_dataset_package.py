"""Scientific boundary checks; fixtures never join the real research package."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    spec = importlib.util.spec_from_file_location(
        "fatigue_package", SCRIPTS / "fatigue_dataset.py"
    )
    package = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    builder_spec = importlib.util.spec_from_file_location(
        "fatigue_builder", SCRIPTS / "build_fatigue_dataset.py"
    )
    builder = importlib.util.module_from_spec(builder_spec)
    builder_spec.loader.exec_module(builder)
finally:
    sys.path.pop(0)

SPEC = {
    "native_min": 0,
    "native_max": 10,
    "higher_native_means_more_fatigue": True,
    "native_scale_name": "fixture",
}


def visits(count=5, participant="fixture:a"):
    return pd.DataFrame(
        [
            {
                "sample_id": f"{participant}-{day}",
                "track_id": "fixture",
                "participant_id": participant,
                "session_id": f"{participant}-visit-{day}",
                "session_start_utc": f"2020-01-{day:02d}T10:00:00+00:00",
                "session_end_utc": f"2020-01-{day:02d}T11:00:00+00:00",
                "report_time_utc": f"2020-01-{day:02d}T10:30:00+00:00",
                "target_native": float(day),
                "measured_motion": 2.0,
                "other_questionnaire_answer": 9.0,
            }
            for day in range(1, count + 1)
        ]
    )


def test_native_scales_and_reversed_fatigue_direction():
    pm = {
        **SPEC,
        "native_min": 1,
        "native_max": 5,
        "higher_native_means_more_fatigue": False,
    }
    np.testing.assert_allclose(package.scale_position([1, 3, 5], pm), [10, 5, 0])
    fs = {**SPEC, "native_max": 100}
    np.testing.assert_allclose(package.scale_position([0, 50, 100], fs), [0, 5, 10])
    with pytest.raises(ValueError):
        package.scale_position([0], pm)


def test_timezone_uncertainty_uses_a_strictly_earlier_full_day():
    report = pd.Timestamp("2020-01-04T09:00:00Z")
    day, upper = package.safe_day_before_report(report)
    assert day == pd.Timestamp("2020-01-02")
    assert upper == pd.Timestamp("2020-01-03T12:00:00Z")
    assert upper < report
    # A source day ending at exactly the answer time is also excluded.
    day, upper = package.safe_day_before_report("2020-01-04T12:00:00Z")
    assert day == pd.Timestamp("2020-01-02")
    assert upper < pd.Timestamp("2020-01-04T12:00:00Z")
    with pytest.raises(ValueError):
        package.safe_day_before_report("2020-01-04 12:00")


def test_every_outer_and_inner_split_stays_with_the_same_person_and_whole_visits():
    data = pd.concat(
        [visits(), visits(3, "fixture:b"), visits(1, "fixture:c")], ignore_index=True
    )
    result, folds = package.assign_personal_splits(data)
    assert len(folds) == 2
    for fold in folds:
        assert not set(fold["train_session_ids"]) & set(fold["test_session_ids"])
        assert not set(fold["inner_train_session_ids"]) & set(
            fold["inner_validation_session_ids"]
        )
        assert set(
            fold["inner_train_session_ids"] + fold["inner_validation_session_ids"]
        ) == set(fold["train_session_ids"])
        assert all(
            fold["participant_id"] in session
            for session in fold["train_session_ids"] + fold["test_session_ids"]
        )
    assert not result.loc[
        result.participant_id.eq("fixture:c"), "benchmark_eligible"
    ].any()
    changed = data.copy()
    changed.target_native = 10 - changed.target_native
    _, other_folds = package.assign_personal_splits(changed)
    assert folds == other_folds  # Held-out answer values cannot select the split.


def test_overlapping_recordings_are_rejected():
    data = visits()
    data.loc[0, "session_end_utc"] = data.loc[1, "session_start_utc"]
    with pytest.raises(ValueError, match="overlap"):
        package.assign_personal_splits(data)


def test_metrics_equalize_sessions_then_people():
    frame = pd.DataFrame(
        {
            "sample_id": [str(i) for i in range(11)],
            "participant_id": ["a", "a"] + ["b"] * 9,
            "session_id": ["a1", "a2"] + ["b1"] * 9,
            "target_native": [0.0] * 11,
        }
    )
    # Person a: mean session error=(4+0)/2=2. Person b: 0.
    result = package.score_frame(frame, np.array([4.0, 0.0] + [0.0] * 9), SPEC)
    assert result["mae_native"] == 1
    assert result["within_one_scale_point_fraction"] == 0.75


def test_severe_underestimation_is_correct_for_reversed_freshness_scale():
    spec = {
        **SPEC,
        "native_min": 1,
        "native_max": 5,
        "higher_native_means_more_fatigue": False,
    }
    frame = pd.DataFrame(
        {
            "sample_id": ["a", "b"],
            "participant_id": ["p", "p"],
            "session_id": ["s1", "s2"],
            "target_native": [1.0, 5.0],
        }
    )
    result = package.score_frame(frame, [2.0, 5.0], spec)
    assert result["high_report_count"] == 1
    assert result["high_report_underestimated_over_one_scale_point_fraction"] == 1
    assert result["mae_native"] == 0.5
    assert result["bias_scale_points_0_10"] == -1.25


@pytest.mark.parametrize("prediction", [[np.nan], [np.inf], [11.0]])
def test_invalid_predictions_never_become_zero_error(prediction):
    frame = pd.DataFrame(
        {
            "sample_id": ["a"],
            "participant_id": ["p"],
            "session_id": ["s"],
            "target_native": [1.0],
        }
    )
    with pytest.raises(ValueError):
        package.score_frame(frame, prediction, SPEC)


def test_mixed_instruments_cannot_be_scored_as_one_target():
    frame = pd.DataFrame(
        {"track_id": ["physical", "daily"], "target_native": [1.0, 2.0]}
    )
    with pytest.raises(ValueError, match="exactly one"):
        package.score_frame(frame, [1.0, 2.0], SPEC)


def temporary_package(tmp_path):
    frame, _ = package.assign_personal_splits(
        pd.concat([visits(), visits(3, "fixture:b")], ignore_index=True)
    )
    frame.to_csv(tmp_path / "observations.csv", index=False)
    schema = {
        "tracks": {
            "fixture": {**SPEC, "feature_profiles": {"motion": ["measured_motion"]}}
        }
    }
    (tmp_path / "schema.json").write_text(json.dumps(schema))
    return frame


def test_loader_allows_only_measured_features_for_one_person(tmp_path):
    temporary_package(tmp_path)
    problem = package.load_personal_problem(tmp_path, "fixture", "fixture:a")
    assert problem["X_train"].columns.tolist() == ["measured_motion"]
    assert len(problem["X_train"]) == 4 and len(problem["X_test"]) == 1
    assert not set(problem["train_metadata"].session_id) & set(
        problem["test_metadata"].session_id
    )
    with pytest.raises(ValueError):
        package.load_personal_problem(tmp_path, "fixture", "unknown_person")


def test_scoring_requires_exact_complete_test_coverage(tmp_path):
    frame = temporary_package(tmp_path)
    test = frame.loc[frame.split.eq("test")]
    predictions = test[["sample_id"]].assign(prediction_native=test.target_native)
    assert (
        package.score_predictions(tmp_path, predictions, "fixture")["mae_native"] == 0
    )
    with pytest.raises(ValueError, match="coverage"):
        package.score_predictions(tmp_path, predictions.iloc[:1], "fixture")
    with pytest.raises(ValueError, match="unique"):
        package.score_predictions(
            tmp_path, pd.concat([predictions, predictions]), "fixture"
        )


def test_conflicting_sensor_packets_are_removed_and_equal_duplicates_collapse():
    frame = pd.DataFrame(
        {"timestamp": [1, 1, 2, 2, 3], "motion": [0.0, 0.0, 4.0, 7.0, 2.0]}
    )
    cleaned = builder.drop_conflicting_sensor_times(frame, ["motion"])
    assert cleaned.timestamp.tolist() == [1, 3]
    assert cleaned.motion.tolist() == [0.0, 2.0]  # An observed zero remains valid.


def test_soccermon_extension_preserves_features_and_original_holdout():
    from math import ceil

    source = SCRIPTS.parent / "data/public/soccermon-longitudinal/session-features.csv"
    real = pd.read_csv(source, float_precision="round_trip")
    b = builder.Builder()
    b.soccermon(source)
    rows = pd.DataFrame(b.rows)
    assert len(rows) == 694
    assert rows.participant_id.nunique() == 5
    assert (
        rows[
            [
                "session_start_utc",
                "session_end_utc",
                "report_time_utc",
                "feature_end_upper_utc",
            ]
        ]
        .isna()
        .all()
        .all()
    )
    split, _ = package.assign_personal_splits(rows, {"soccermon_session_rpe": "floor"})
    assert split.split.eq("test").sum() == 136
    for player, original in real.groupby("player_id"):
        original = original.sort_values("session_date")
        local = split.loc[split.source_player_id.eq(player)].sort_values(
            "source_session_date"
        )
        assert local.source_session_date.tolist() == original.session_date.tolist()
        np.testing.assert_array_equal(local.target_native, original.session_rpe_0_10)
        np.testing.assert_array_equal(
            local[["soc_" + c for c in builder.SOCCER_FEATURES]],
            original[builder.SOCCER_FEATURES],
        )
        assert (
            local.loc[local.split.eq("test"), "source_session_date"].tolist()
            == original.session_date.iloc[ceil(len(original) * 0.8) :].tolist()
        )
    assert "physiology" not in str(
        builder.TRACKS["soccermon_session_rpe"]["feature_profiles"]
    )


def test_v2_extension_does_not_change_original_reports_or_splits():
    root = SCRIPTS.parent / "data/benchmarks"
    old = (
        pd.read_csv(
            root / "fatigue-suite-v1/observations.csv", float_precision="round_trip"
        )
        .set_index("sample_id")
        .sort_index()
    )
    new = pd.read_csv(
        root / "fatigue-suite-v2/observations.csv", float_precision="round_trip"
    ).set_index("sample_id")
    pd.testing.assert_frame_equal(
        old, new.loc[old.index, old.columns], check_dtype=False
    )
