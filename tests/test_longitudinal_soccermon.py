"""Offline real-data benchmark boundaries; fixtures never enter real reports."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
try:
    import prepare_longitudinal_soccermon as extraction

    spec = importlib.util.spec_from_file_location(
        "longitudinal_benchmark", SCRIPTS / "benchmark_longitudinal_soccermon.py"
    )
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
finally:
    sys.path.pop(0)


def source_recording(times, speed=6):
    return pd.DataFrame(
        {
            "time": pd.to_timedelta(times, unit="s"),
            "speed": speed,
            "lat": 63.4,
            "lon": 10.4,
            "num_satellites": 8,
        }
    )


def test_known_session_distance_and_sprint_seconds_without_fabricated_modalities():
    result = extraction.extract_workload(source_recording(np.arange(1201)), 20)
    assert result["distance_from_speed_m"] == pytest.approx(7200)
    assert result["session_high_speed_time_s"] == 1200
    assert result["observed_duration_s"] == 1200
    assert result["observed_coverage_ratio"] == 1
    assert "height_cm" not in result and "imu_acceleration_rms_mps2" not in result


def test_fast_timestamp_bins_match_original_conversion_and_fallback():
    for values in [
        pd.Series(["00:00:00.0", "12:45:40.999999", "23:59:59.1"]),
        pd.Series(["1 days 00:00:01", "00:00:05"]),
        pd.Series(pd.to_timedelta([0, 1.9, 3600], unit="s")),
    ]:
        expected = np.floor(pd.to_timedelta(values).dt.total_seconds().to_numpy())
        np.testing.assert_array_equal(extraction.recording_seconds(values), expected)


def test_native_arrow_reader_preserves_every_workload_feature():
    frame = source_recording(np.arange(1201))
    frame["time"] = [f"00:{t // 60:02d}:{t % 60:02d}.5" for t in range(1201)]
    native = extraction.extract_workload(
        pa.Table.from_pandas(frame, preserve_index=False), 20
    )
    original = extraction.extract_workload(frame, 20)
    assert native == original


def test_same_gps_duration_cannot_be_assigned_to_a_mismatched_report():
    with pytest.raises(ValueError, match="30%"):
        extraction.extract_workload(source_recording(np.arange(1201)), 60)


def test_large_sensor_gap_is_rejected_not_filled_as_running():
    times = np.r_[np.arange(401), np.arange(801, 1201)]
    with pytest.raises(ValueError, match="80%"):
        extraction.extract_workload(source_recording(times), 20)


def test_session_split_keeps_dates_separate_and_common_tail_constant():
    frame = pd.DataFrame(
        {"session_date": pd.date_range("2020-01-01", periods=20).strftime("%Y-%m-%d")}
    )
    for fraction in [0.1, 0.2, 0.3, 0.4, 0.5]:
        calibration, test, common = benchmark.split_sessions(
            frame.sample(frac=1, random_state=42), fraction
        )
        assert len(calibration) == int(np.ceil(20 * fraction))
        assert calibration.session_date.max() < test.session_date.min()
        assert common.session_date.tolist() == frame.iloc[10:].session_date.tolist()
        assert set(calibration.session_date).isdisjoint(test.session_date)


def test_each_player_has_equal_weight_in_summary():
    rows = [{"method": "fixture", "player_id": "a", "reported": 4, "predicted": 6}]
    rows += [{"method": "fixture", "player_id": "b", "reported": 4, "predicted": 4}] * 9
    result = benchmark.summarize(rows)[0]
    assert result["mae_0_10"] == 1
    assert result["within_one_point_fraction"] == 0.5


def test_shared_starting_data_exclude_target_and_all_later_donor_sessions():
    dates = pd.date_range("2020-01-01", periods=30).strftime("%Y-%m-%d")
    frame = pd.DataFrame(
        [
            {"player_id": p, "session_date": d, "session_rpe_0_10": 5}
            for p in ["a", "b", "c"]
            for d in dates
        ]
    )
    donors, cutoff = benchmark.initial_donors(frame, "a")
    assert cutoff == "2020-01-04"
    assert set(donors.player_id) == {"b", "c"}
    assert donors.session_date.max() == "2020-01-03"
    frame.loc[frame.session_date >= cutoff, "session_rpe_0_10"] = 10
    after, _ = benchmark.initial_donors(frame, "a")
    pd.testing.assert_frame_equal(donors, after)


def test_predictions_reject_infinity_before_clipping_to_valid_range():
    test = pd.DataFrame(
        {
            "player_id": ["fixture"],
            "session_date": ["2020-01-01"],
            "session_rpe_0_10": [6],
        }
    )
    with pytest.raises(ValueError):
        benchmark.add([], "fixture", test, [np.inf])
