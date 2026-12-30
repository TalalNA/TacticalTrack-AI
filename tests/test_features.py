import pytest
from pydantic import ValidationError

from tacticaltrack.features import Measurement, extract_features


def samples(duration=30, speed=6.0, acceleration=3.0):
    return [
        Measurement(
            timestamp_s=t,
            speed_mps=speed,
            total_distance_m=t * speed,
            linear_acceleration_mps2=acceleration,
        )
        for t in range(duration + 1)
    ]


def test_known_constant_motion():
    features = extract_features(samples())
    assert features["total_distance_m"] == 180
    assert features["current_speed_mps"] == 6
    assert features["window_distance_m"] == 180
    assert features["mean_speed_mps"] == 6
    assert features["speed_std_mps"] == 0
    assert features["high_intensity_run_ratio"] == 1
    assert features["high_intensity_acceleration_ratio"] == 1
    assert features["speed_change_frequency_hz"] == 0


def test_old_samples_do_not_change_window_features():
    points = samples(60)
    assert extract_features(points) == extract_features(points[-31:])


def test_ratio_is_weighted_by_elapsed_time():
    points = samples(10, speed=0, acceleration=0)
    points[-1] = points[-1].model_copy(update={"speed_mps": 6.0})
    assert extract_features(points)["high_intensity_run_ratio"] == pytest.approx(0.1)
    # Add an extra low-speed packet halfway through a low-speed interval.
    points.insert(1, points[0].model_copy(update={"timestamp_s": 0.5}))
    assert extract_features(points)["high_intensity_run_ratio"] == pytest.approx(0.1)


@pytest.mark.parametrize(
    "case", ["duplicate", "out_of_order", "distance_reset", "gap", "short"]
)
def test_invalid_windows_are_rejected(case):
    points = samples()
    if case == "duplicate":
        points.insert(1, points[0])
    elif case == "out_of_order":
        points.reverse()
    elif case == "distance_reset":
        points[-1] = points[-1].model_copy(update={"total_distance_m": 0})
    elif case == "gap":
        points = points[:10] + points[15:]
    else:
        points = points[:5]
    with pytest.raises(ValueError):
        extract_features(points)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 16])
def test_measurement_rejects_invalid_speeds(value):
    with pytest.raises(ValidationError):
        Measurement(
            timestamp_s=1,
            speed_mps=value,
            total_distance_m=0,
            linear_acceleration_mps2=0,
        )
