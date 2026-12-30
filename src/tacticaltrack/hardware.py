"""Features computed from the sensors the prototype actually has.

No target rating is used to compute a feature. Position geometry is optional;
missing modalities are returned as None, never invented as zero measurements.
"""

import numpy as np

from tacticaltrack.recovery import movement_recovery_features

HARDWARE_FEATURE_VERSION = 2
# Preserve the saved public feature contract. Personal workload additions have
# their own version and do not reinterpret any existing public-model input.
PERSONAL_WORKLOAD_FEATURE_VERSION = 1
PERSONAL_WORKLOAD_FEATURES = ["reported_total_distance_m", "window_sprint_time_s"]
SPRINT_BAND_SPEED_MPS = (
    5.5  # Existing prototype bin: 19.8 km/h, not a universal cutoff.
)
MOTION_FEATURES = [
    "duration_s",
    "distance_from_speed_m",
    "mean_speed_mps",
    "max_speed_mps",
    "p95_speed_mps",
    "speed_std_mps",
    "stationary_ratio",
    "walking_ratio",
    "jogging_ratio",
    "running_ratio",
    "sprinting_ratio",
    "mean_positive_acceleration_mps2",
    "mean_deceleration_mps2",
    "peak_acceleration_mps2",
    "peak_deceleration_mps2",
    "high_acceleration_ratio",
    "high_deceleration_ratio",
    "acceleration_events",
    "deceleration_events",
    "starts",
    "stops",
    "speed_variation_mps",
    "mean_abs_speed_jerk_mps3",
]
POSITION_FEATURES = [
    "position_path_m",
    "net_displacement_m",
    "path_efficiency",
    "position_spread_m",
    "turns_over_45_deg",
]
IMU_FEATURES = [
    "imu_mean_abs_acceleration_mps2",
    "imu_acceleration_rms_mps2",
    "imu_peak_positive_acceleration_mps2",
    "imu_peak_deceleration_mps2",
]
ALL_HARDWARE_FEATURES = [
    *MOTION_FEATURES,
    *POSITION_FEATURES,
    *IMU_FEATURES,
    "height_cm",
    "weight_kg",
]


def motion_features(
    times, speeds, *, x=None, y=None, position_valid=None, acceleration=None
) -> dict:
    t = np.asarray(times, dtype=float)
    v = np.asarray(speeds, dtype=float)
    if (
        t.ndim != 1
        or v.ndim != 1
        or len(t) < 3
        or t.shape != v.shape
        or not np.isfinite(t).all()
        or not np.isfinite(v).all()
    ):
        raise ValueError(
            "At least three finite synchronized timestamps and speeds are needed."
        )
    dt = np.diff(t)
    if (dt <= 0).any() or (v < 0).any() or (v > 15).any():
        raise ValueError(
            "Chronological timestamps and speed between 0 and 15 m/s are required."
        )
    duration = t[-1] - t[0]
    if duration < 10:
        raise ValueError("At least 10 seconds of motion are needed.")
    valid = dt <= 2
    observed = dt[valid].sum()
    if observed / duration < 0.8:
        raise ValueError(
            "Motion coverage below 80%; missing intervals cannot be treated as rest."
        )
    weights = dt[valid]
    end_speed = v[1:][valid]
    a = np.diff(v)[valid] / weights
    mean = np.average(end_speed, weights=weights)
    # Count threshold crossings as events, not the number of packets above a threshold.
    high_acc = np.r_[False, valid & ((np.diff(v) / dt) >= 2.5)]
    high_dec = np.r_[False, valid & ((np.diff(v) / dt) <= -2.5)]

    # Event counting uses the full time index to reset at actual missing intervals.
    def interval_events(mask):
        return int(np.count_nonzero(mask & ~np.r_[False, mask[:-1]]))

    acceleration_all = np.diff(v) / dt
    jerk_valid = valid[1:] & valid[:-1]
    jerk = np.abs(np.diff(acceleration_all))[jerk_valid] / dt[1:][jerk_valid]
    result = {
        "duration_s": float(duration),
        "distance_from_speed_m": float(
            np.sum((v[:-1][valid] + end_speed) * 0.5 * weights)
        ),
        "mean_speed_mps": float(mean),
        "max_speed_mps": float(v.max()),
        "p95_speed_mps": float(np.percentile(end_speed, 95)),
        "speed_std_mps": float(
            np.sqrt(np.average((end_speed - mean) ** 2, weights=weights))
        ),
        "stationary_ratio": float(np.average(end_speed < 0.5, weights=weights)),
        "walking_ratio": float(
            np.average((end_speed >= 0.5) & (end_speed < 2), weights=weights)
        ),
        "jogging_ratio": float(
            np.average((end_speed >= 2) & (end_speed < 4), weights=weights)
        ),
        "running_ratio": float(
            np.average(
                (end_speed >= 4) & (end_speed < SPRINT_BAND_SPEED_MPS), weights=weights
            )
        ),
        "sprinting_ratio": float(
            np.average(end_speed >= SPRINT_BAND_SPEED_MPS, weights=weights)
        ),
        "mean_positive_acceleration_mps2": float(
            np.average(np.maximum(a, 0), weights=weights)
        ),
        "mean_deceleration_mps2": float(np.average(np.maximum(-a, 0), weights=weights)),
        "peak_acceleration_mps2": float(max(0, a.max())),
        "peak_deceleration_mps2": float(max(0, -a.min())),
        "high_acceleration_ratio": float(np.average(a >= 2.5, weights=weights)),
        "high_deceleration_ratio": float(np.average(a <= -2.5, weights=weights)),
        "acceleration_events": interval_events(high_acc),
        "deceleration_events": interval_events(high_dec),
        "starts": int(np.count_nonzero(valid & (v[:-1] < 0.5) & (v[1:] >= 0.5))),
        "stops": int(np.count_nonzero(valid & (v[:-1] >= 0.5) & (v[1:] < 0.5))),
        "speed_variation_mps": float(np.abs(np.diff(v))[valid].sum()),
        "mean_abs_speed_jerk_mps3": float(np.average(jerk, weights=dt[1:][jerk_valid]))
        if jerk.size
        else 0.0,
        **{name: None for name in [*POSITION_FEATURES, *IMU_FEATURES]},
    }
    if x is not None and y is not None:
        if np.asarray(x).shape != t.shape or np.asarray(y).shape != t.shape:
            raise ValueError("Position and speed timestamps must align.")
        xy = np.column_stack([x, y]).astype(float)
        if len(xy) != len(t):
            raise ValueError("Position and speed timestamps must align.")
        point_valid = np.isfinite(xy).all(axis=1)
        if position_valid is not None:
            if np.asarray(position_valid).shape != t.shape:
                raise ValueError("Position quality flags must align with timestamps.")
            point_valid &= np.asarray(position_valid, dtype=bool)
        pair_valid = valid & point_valid[:-1] & point_valid[1:]
        displacement = np.diff(xy, axis=0)
        distances = np.linalg.norm(displacement, axis=1)
        # A plausible position interval must respect a generous speed ceiling
        # (15 m/s human-speed limit plus a 10 m/s GPS-jitter allowance).
        pair_valid &= distances / dt <= 25
        supported = (
            point_valid
            & np.r_[pair_valid[0], pair_valid[:-1] | pair_valid[1:], pair_valid[-1]]
        )
        usable_indices = np.flatnonzero(supported)
        if (
            dt[pair_valid].sum() / duration >= 0.8
            and len(usable_indices) >= 3
            and t[usable_indices[-1]] - t[usable_indices[0]] >= duration * 0.8
        ):
            path = distances[pair_valid].sum()
            net = float(np.linalg.norm(xy[usable_indices[-1]] - xy[usable_indices[0]]))
            usable = pair_valid & (distances >= 2) & (v[1:] >= 0.5)
            adjacent = usable[1:] & usable[:-1]
            left, right = displacement[:-1][adjacent], displacement[1:][adjacent]
            angles = np.degrees(
                np.arccos(
                    np.clip(
                        np.sum(left * right, axis=1)
                        / (
                            np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
                        ),
                        -1,
                        1,
                    )
                )
            )
            positions = xy[supported]
            result.update(
                position_path_m=float(path),
                net_displacement_m=net,
                path_efficiency=float(min(1, net / path)) if path > 0 else 0.0,
                position_spread_m=float(np.sqrt(np.var(positions, axis=0).sum())),
                turns_over_45_deg=int(np.count_nonzero(angles >= 45)),
            )
    if acceleration is not None:
        imu = np.asarray(acceleration, dtype=float)
        if imu.shape != t.shape or not np.isfinite(imu).all():
            raise ValueError("IMU acceleration must be finite and synchronized.")
        imu = imu[1:][valid]
        result.update(
            imu_mean_abs_acceleration_mps2=float(
                np.average(np.abs(imu), weights=weights)
            ),
            imu_acceleration_rms_mps2=float(
                np.sqrt(np.average(imu**2, weights=weights))
            ),
            imu_peak_positive_acceleration_mps2=float(max(0, imu.max())),
            imu_peak_deceleration_mps2=float(max(0, -imu.min())),
        )
    return result


def features_from_track(samples, profile, *, window_seconds=30):
    if not samples:
        raise ValueError("At least three chronological samples are needed.")
    times = np.asarray([p.timestamp_s for p in samples], dtype=float)
    if not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError(
            "Timestamps must be finite and strictly increasing before windowing."
        )
    if window_seconds is not None and (
        not np.isfinite(window_seconds) or window_seconds <= 0
    ):
        raise ValueError("Window length must be finite and positive.")
    if window_seconds is not None:
        samples = [
            p
            for p in samples
            if p.timestamp_s >= samples[-1].timestamp_s - window_seconds
        ]
    features = motion_features(
        [p.timestamp_s for p in samples],
        [p.speed_kmh / 3.6 for p in samples],
        x=[p.x_m for p in samples],
        y=[p.y_m for p in samples],
        position_valid=[
            p.gps_accuracy_m is not None and p.gps_accuracy_m <= 5 for p in samples
        ],
        acceleration=[p.linear_acceleration_mps2 for p in samples],
    )
    return {
        **features,
        **personal_workload_features(samples, window_seconds=None),
        "height_cm": profile.height_cm,
        "weight_kg": profile.weight_kg,
    }


def personal_workload_features(samples, *, window_seconds=30):
    """Known total odometer distance and observed sprint-band seconds.

    Odometer distance is supplied by the device since session start; it is not
    net pitch displacement or inferred unobserved running. Sprint seconds use
    elapsed supported intervals, assigned by their ending speed, as in the
    existing intensity ratios. Gaps over two seconds never become sprint time.
    """
    if len(samples) < 2:
        raise ValueError(
            "Workload needs chronological samples and a cumulative distance."
        )
    t = np.asarray([s.timestamp_s for s in samples], float)
    speed = np.asarray([s.speed_kmh / 3.6 for s in samples], float)
    distance = np.asarray([s.total_distance_km for s in samples], float)
    dt = np.diff(t)
    if (
        len(t) < 2
        or not np.isfinite(np.r_[t, speed, distance]).all()
        or (dt <= 0).any()
        or (speed < 0).any()
        or (speed > 15).any()
        or (distance < 0).any()
        or (np.diff(distance) < 0).any()
    ):
        raise ValueError(
            "Workload requires finite chronological samples and nondecreasing cumulative distance."
        )
    if window_seconds is not None:
        if not np.isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError("Workload window must be finite and positive.")
        keep = t >= t[-1] - window_seconds
        t, speed, distance = t[keep], speed[keep], distance[keep]
        if len(t) < 2:
            raise ValueError("Workload window needs at least two samples.")
        dt = np.diff(t)
    total_distance_m = float(distance[-1] * 1000)
    if not np.isfinite(total_distance_m):
        raise ValueError("Cumulative distance cannot be represented in metres.")
    supported = dt <= 2
    return {
        "reported_total_distance_m": total_distance_m,
        "window_sprint_time_s": float(
            dt[supported & (speed[1:] >= SPRINT_BAND_SPEED_MPS)].sum()
        )
        if supported.any()
        else None,
    }


def fatigue_history_features(samples):
    """Causal context from accepted session samples, never from player answers.

    Keep the version-2 instantaneous/public feature contract intact. These extra
    features have a separate contract in the personal learner. Unsupported gaps
    contribute neither distance nor assumed rest; coverage is explicitly given.
    """
    if len(samples) < 2:
        raise ValueError(
            "At least two accepted samples are needed for fatigue history."
        )
    t = np.asarray([p.timestamp_s for p in samples], float)
    v = np.asarray([p.speed_kmh / 3.6 for p in samples], float)
    dt = np.diff(t)
    if (
        not np.isfinite(t).all()
        or not np.isfinite(v).all()
        or (dt <= 0).any()
        or (v < 0).any()
        or (v > 15).any()
    ):
        raise ValueError(
            "Fatigue history requires finite chronological measured samples."
        )
    valid = dt <= 2
    observed = float(dt[valid].sum())
    recent = valid & (t[:-1] >= t[-1] - 300)
    recent_s = float(dt[recent].sum())
    return {
        "history_observed_s": observed,
        "history_elapsed_s": float(t[-1] - t[0]),
        "history_coverage_ratio": observed / float(t[-1] - t[0]),
        "history_distance_m": float(
            np.sum((v[:-1][valid] + v[1:][valid]) * 0.5 * dt[valid])
        ),
        "history_high_speed_s": float(
            dt[valid & (v[1:] >= SPRINT_BAND_SPEED_MPS)].sum()
        ),
        "history_speed_variation_mps": float(np.abs(np.diff(v))[valid].sum()),
        "recent_300s_mean_speed_mps": float(
            np.average(v[1:][recent], weights=dt[recent])
        )
        if recent_s
        else None,
        "recent_300s_stationary_ratio": float(
            np.average(v[1:][recent] < 0.5, weights=dt[recent])
        )
        if recent_s
        else None,
        **movement_recovery_features(t, v, high_speed_mps=SPRINT_BAND_SPEED_MPS),
    }
