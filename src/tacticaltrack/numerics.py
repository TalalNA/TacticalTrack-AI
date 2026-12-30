"""Shared numerical boundary for all 0–10 report-model predictions."""

import numpy as np

from tacticaltrack.recovery import RECOVERY_HORIZONS_S


def validate_feature_values(frame):
    """All current report inputs are nonnegative magnitudes, ratios or profiles."""
    values = np.asarray(frame, dtype=float)
    if values.ndim != 2 or 0 in values.shape or not np.isfinite(values).all():
        raise ValueError("Prediction inputs must be finite numerical measurements.")
    if (values < 0).any():
        raise ValueError("Report features must be nonnegative magnitudes.")
    names = set(getattr(frame, "columns", []))
    for horizon in RECOVERY_HORIZONS_S:
        prefix = f"recovery_{horizon}s_"
        observed = prefix + "observed_s"
        if observed in names:
            if (frame[observed] > horizon + 1e-9).any():
                raise ValueError("Recovery observation time exceeds its window.")
            for suffix in ("stationary_s", "low_activity_s", "high_speed_s"):
                duration = prefix + suffix
                if (
                    duration in names
                    and (frame[duration] > frame[observed] + 1e-9).any()
                ):
                    raise ValueError("Recovery intensity time exceeds observed time.")
        memory = prefix + "effort_memory_m2_s2"
        if memory in names and (frame[memory] > 15**2 + 1e-9).any():
            raise ValueError("Recovery effort memory exceeds supported squared speed.")
        stationary, low, high = (
            prefix + s for s in ("stationary_s", "low_activity_s", "high_speed_s")
        )
        if {stationary, low}.issubset(names) and (
            frame[stationary] > frame[low] + 1e-9
        ).any():
            raise ValueError("Stationary time must be included in low-activity time.")
        if {observed, low, high}.issubset(names) and (
            frame[low] + frame[high] > frame[observed] + 1e-9
        ).any():
            raise ValueError("Disjoint low/high-speed time exceeds observed time.")
    for longer, shorter in [
        ("history_observed_s", "observed_since_last_gap_s"),
        *[
            ("observed_since_last_gap_s", f"current_{band}_streak_s")
            for band in ("stationary", "low_activity", "non_high_speed", "high_speed")
        ],
    ]:
        if {longer, shorter}.issubset(names) and (
            frame[shorter] > frame[longer] + 1e-9
        ).any():
            raise ValueError("Movement/rest streak exceeds its observed history.")
    for elapsed, sprint in [
        ("duration_s", "window_sprint_time_s"),
        ("history_observed_s", "history_high_speed_s"),
    ]:
        if {elapsed, sprint}.issubset(getattr(frame, "columns", [])) and (
            frame[sprint] > frame[elapsed] + 1e-9
        ).any():
            raise ValueError(
                "Observed sprint time cannot exceed its observation duration."
            )
    for name in getattr(frame, "columns", []):
        if (name.endswith("_ratio") or name == "path_efficiency") and (
            frame[name] > 1 + 1e-12
        ).any():
            raise ValueError(
                "Feature ratios and path efficiency must be between 0 and 1."
            )
    bins = [
        "stationary_ratio",
        "walking_ratio",
        "jogging_ratio",
        "running_ratio",
        "sprinting_ratio",
    ]
    if set(bins).issubset(getattr(frame, "columns", [])) and not np.allclose(
        frame[bins].sum(axis=1), 1, rtol=0, atol=1e-9
    ):
        raise ValueError("Disjoint speed-bin ratios must sum to one.")


def bounded_report_predictions(model, frame):
    """Reject invalid values/shapes before clipping finite regression estimates.

    Clipping infinity first would fabricate a valid score of 10. This boundary
    is shared by candidate selection, promotion, serving and public replay.
    """
    validate_feature_values(frame)
    prediction = np.asarray(model.predict(frame), dtype=float)
    if prediction.shape != (len(frame),) or not np.isfinite(prediction).all():
        raise ValueError("The fatigue/exertion model returned an invalid prediction.")
    return np.clip(prediction, 0, 10)
