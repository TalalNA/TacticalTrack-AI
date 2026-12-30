"""Causal effort/rest history for learning a player's current fatigue.

These are measured movement summaries, not physiological fatigue or a battery
percentage. Fixed memory horizons are candidate input features, not assumed
player recovery rates. The personal regressor learns their relation to genuine
fatigue reports, including reports collected during rest.
"""

import numpy as np

RECOVERY_FEATURE_VERSION = 1
RECOVERY_HORIZONS_S = (60, 300, 900)
STATIONARY_SPEED_MPS = 0.5
LOW_ACTIVITY_SPEED_MPS = 2.0
RECOVERY_FEATURES = [
    *[
        f"recovery_{h}s_{name}"
        for h in RECOVERY_HORIZONS_S
        for name in (
            "observed_s",
            "coverage_ratio",
            "stationary_s",
            "low_activity_s",
            "high_speed_s",
            "distance_m",
            "effort_memory_m2_s2",
        )
    ],
    "current_stationary_streak_s",
    "current_low_activity_streak_s",
    "current_non_high_speed_streak_s",
    "current_high_speed_streak_s",
    "history_high_speed_bouts",
    "history_unknown_s",
    "observed_since_last_gap_s",
]


def movement_recovery_features(times, speeds, *, high_speed_mps):
    """Summarize only the supplied past/current recording, using elapsed time.

    Supported intervals are <=2 seconds, matching the existing sensor contract.
    Endpoint speed assigns intensity bands. Distance integrates linearly between
    samples. Recent windows clip boundary intervals exactly. Low activity
    includes standing; these two durations overlap intentionally.

    Effort memories are exponentially filtered squared speed on an OBSERVED
    clock: y <- exp(-dt/h)*y + (1-exp(-dt/h))*speed**2. Unknown gaps never
    replenish this proxy. Rest streaks reset at gaps, and coverage/unknown-time
    inputs expose the uncertainty. Initial zero means no observed prior load,
    not a claim that the player arrived fresh. No report/prediction is an input.
    """
    t, v = np.asarray(times, float), np.asarray(speeds, float)
    if (
        t.ndim != 1
        or t.shape != v.shape
        or len(t) < 2
        or not np.isfinite(t).all()
        or not np.isfinite(v).all()
        or not np.isfinite(high_speed_mps)
        or high_speed_mps <= LOW_ACTIVITY_SPEED_MPS
        or (v < 0).any()
        or (v > 15).any()
    ):
        raise ValueError(
            "Recovery history requires aligned finite measured times and speeds."
        )
    dt = np.diff(t)
    if not np.isfinite(dt).all() or (dt <= 0).any():
        raise ValueError("Recovery history requires chronological samples.")
    valid, end_speed = dt <= 2, v[1:]
    stationary = end_speed < STATIONARY_SPEED_MPS
    low = end_speed < LOW_ACTIVITY_SPEED_MPS
    high = end_speed >= high_speed_mps
    result = {}
    for horizon in RECOVERY_HORIZONS_S:
        start = np.maximum(t[:-1], t[-1] - horizon)
        overlap = np.where(valid, np.maximum(0, t[1:] - start), 0)
        observed = float(overlap.sum())
        prefix = f"recovery_{horizon}s_"
        result[prefix + "observed_s"] = observed
        result[prefix + "coverage_ratio"] = observed / min(horizon, t[-1] - t[0])
        for name, mask in (
            ("stationary_s", stationary),
            ("low_activity_s", low),
            ("high_speed_s", high),
        ):
            result[prefix + name] = float(overlap[mask].sum()) if observed else None
        # Exact trapezoid integral when a recent-window boundary cuts a
        # supported interval. Never bridge unobserved intervals.
        fraction = overlap / dt
        speed_at_clip = v[1:] - (v[1:] - v[:-1]) * fraction
        result[prefix + "distance_m"] = (
            float(np.sum((speed_at_clip + v[1:]) * 0.5 * overlap)) if observed else None
        )
    # Closed-form recurrence: linear in history length, vectorized, and safe
    # from exponential overflow. Its observed clock pauses at unknown gaps.
    supported_dt = dt[valid]
    clock = np.cumsum(supported_dt)
    for horizon in RECOVERY_HORIZONS_S:
        memory = (
            np.sum(
                end_speed[valid] ** 2
                * -np.expm1(-supported_dt / horizon)
                * np.exp(-(clock[-1] - clock) / horizon)
            )
            if len(clock)
            else None
        )
        result[f"recovery_{horizon}s_effort_memory_m2_s2"] = (
            float(memory) if memory is not None else None
        )

    def trailing_seconds(mask):
        breaks = np.flatnonzero(~(valid & mask))
        start = int(breaks[-1]) + 1 if len(breaks) else 0
        return float(dt[start:].sum())

    for name, mask in zip(
        ("stationary", "low_activity", "non_high_speed", "high_speed"),
        (stationary, low, ~high, high),
    ):
        result[f"current_{name}_streak_s"] = (
            trailing_seconds(mask) if valid[-1] else None
        )
    supported_high = valid & high
    bouts = np.count_nonzero(supported_high & ~np.r_[False, supported_high[:-1]])
    result.update(
        {
            "history_high_speed_bouts": int(bouts),
            "history_unknown_s": float(dt[~valid].sum()),
            "observed_since_last_gap_s": trailing_seconds(np.ones_like(valid)),
        }
    )
    return result
