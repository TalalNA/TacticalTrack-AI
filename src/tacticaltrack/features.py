"""One feature definition shared by training and serving.

Inputs are processed backend measurements, not raw GPS/IMU vectors.
"""

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

FEATURE_VERSION = 2
LABELS = ["Normal", "Moderate", "High"]
WINDOW_SECONDS = 30.0
MIN_WINDOW_SECONDS = 10.0
MAX_GAP_SECONDS = 2.0
HIGH_SPEED_MPS = 5.5
HIGH_ACCEL_MPS2 = 2.5
SPEED_CHANGE_MPS2 = 1.0
FEATURE_NAMES = [
    "total_distance_m",
    "current_speed_mps",
    "mean_speed_mps",
    "speed_std_mps",
    "high_intensity_run_ratio",
    "high_intensity_acceleration_ratio",
    "speed_change_frequency_hz",
    "mean_abs_acceleration_mps2",
    "window_distance_m",
    "height_cm",
    "weight_kg",
]


class Measurement(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    timestamp_s: float = Field(ge=0)
    speed_mps: float = Field(ge=0, le=15)
    total_distance_m: float = Field(ge=0)
    linear_acceleration_mps2: float = Field(ge=-50, le=50)


def extract_features(samples: list[Measurement]) -> dict[str, float]:
    if len(samples) < 2:
        raise ValueError("At least two measurements are required.")
    times = np.array([s.timestamp_s for s in samples])
    if np.any(np.diff(times) <= 0):
        raise ValueError("Timestamps must be strictly increasing; remove duplicates.")
    if any(
        b.total_distance_m < a.total_distance_m for a, b in zip(samples, samples[1:])
    ):
        raise ValueError("Total distance must not decrease within a player session.")
    samples = [s for s in samples if s.timestamp_s >= times[-1] - WINDOW_SECONDS]
    times = np.array([s.timestamp_s for s in samples])
    duration = times[-1] - times[0]
    if duration < MIN_WINDOW_SECONDS:
        raise ValueError(
            "Collect at least 10 seconds of measurements before inference."
        )
    dt = np.diff(times)
    if np.any(dt > MAX_GAP_SECONDS):
        raise ValueError(
            "Window contains a gap over 2 seconds; wait for a fresh window."
        )
    speeds = np.array([s.speed_mps for s in samples])
    acc = np.array([s.linear_acceleration_mps2 for s in samples])
    # Each interval uses its ending measurement. Weight by time rather than
    # packet count so moderate sampling jitter does not bias intensity ratios.
    mean_speed = np.average(speeds[1:], weights=dt)
    values = [
        samples[-1].total_distance_m,
        speeds[-1],
        mean_speed,
        np.sqrt(np.average((speeds[1:] - mean_speed) ** 2, weights=dt)),
        np.average(speeds[1:] >= HIGH_SPEED_MPS, weights=dt),
        np.average(np.abs(acc[1:]) >= HIGH_ACCEL_MPS2, weights=dt),
        np.count_nonzero(np.abs(np.diff(speeds)) / dt >= SPEED_CHANGE_MPS2) / duration,
        np.average(np.abs(acc[1:]), weights=dt),
        samples[-1].total_distance_m - samples[0].total_distance_m,
    ]
    return dict(zip(FEATURE_NAMES[:-2], map(float, values), strict=True))


def extract_model_features(
    samples: list[Measurement], height_cm: float, weight_kg: float
) -> dict[str, float]:
    if not 100 <= height_cm <= 250 or not 25 <= weight_kg <= 250:
        raise ValueError("Profile requires height 100–250 cm and weight 25–250 kg.")
    return {
        **extract_features(samples),
        "height_cm": float(height_cm),
        "weight_kg": float(weight_kg),
    }
