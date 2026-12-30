"""Empirical prequential prediction intervals, without time-series guarantees.

Use genuine resolved pre-answer forecasts only. A rolling error quantile under
model updates and temporal dependence is advisory; nominal coverage is a target,
not a calibrated probability for an individual player or future observation.
"""

import math

import numpy as np
import pandas as pd

INTERVAL_VERSION = 1


def score_quantile(scores, *, coverage=0.9, minimum_sessions=20, window=50):
    if not np.isfinite(coverage) or not 0 < coverage < 1:
        raise ValueError("Coverage must be between zero and one")
    if (
        any(
            not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v < 1
            for v in (minimum_sessions, window)
        )
        or window < minimum_sessions
    ):
        raise ValueError(
            "Expected positive integer minimum/window with window >= minimum"
        )
    values = np.asarray(scores, float)
    if (
        values.ndim != 1
        or not np.isfinite(values).all()
        or ((values < 0) | (values > 10)).any()
    ):
        raise ValueError("Nonconformity scores must be finite and bounded to 0–10")
    recent = values[-window:]
    rank = math.ceil((len(recent) + 1) * coverage)
    available = len(recent) >= minimum_sessions and rank <= len(recent)
    return {
        "available": available,
        "schema_version": INTERVAL_VERSION,
        "method": "rolling_session_score_quantile",
        "nominal_coverage": float(coverage),
        "coverage_guaranteed": False,
        "calibrated_individual_probability": False,
        "calibration_sessions": len(recent),
        "minimum_sessions": minimum_sessions,
        "window_sessions": window,
        "rank": rank,
        "radius_0_10": float(np.sort(recent)[rank - 1]) if available else None,
        "reason": None if available else "insufficient_genuine_forecast_sessions",
    }


def interval_from_scores(prediction, scores, *, lower=None, upper=None, **kwargs):
    if not np.isfinite(prediction) or not 0 <= prediction <= 10:
        raise ValueError("Expected a finite bounded point prediction")
    state = score_quantile(scores, **kwargs)
    if lower is None and upper is None:
        lower = upper = float(prediction)
    if (
        lower is None
        or upper is None
        or not np.isfinite([lower, upper]).all()
        or not 0 <= lower <= upper <= 10
    ):
        raise ValueError("Expected finite ordered bounded base endpoints")
    if not state["available"]:
        return {**state, "lower_0_10": None, "upper_0_10": None}
    radius = state["radius_0_10"]
    return {
        **state,
        "lower_0_10": float(max(0, lower - radius)),
        "upper_0_10": float(min(10, upper + radius)),
    }


def calibration_from_saved_reports(
    frame, *, coverage=0.9, minimum_sessions=20, window=50, before=None
):
    """One maximum absolute pre-answer error per genuine completed session.

    Input is the authoritative training snapshot, already restricted to completed
    measured sessions. Unscored reports stay absent rather than being refitted.
    Calibration is descriptive across historical model versions, not validation
    of the newly fitted serving model. This function never writes player data.
    """
    required = {
        "player_id",
        "session_id",
        "window_id",
        "source",
        "fatigue_0_10",
        "pre_feedback_prediction",
        "pre_feedback_model_version",
        "session_completed_at",
        "label_available_at",
    }
    if not required.issubset(frame.columns):
        return {
            "available": False,
            "reason": "no_saved_pre_answer_forecasts",
            "schema_version": INTERVAL_VERSION,
        }
    if frame.player_id.nunique() != 1 or not frame.source.eq("sensor").all():
        raise ValueError(
            "Interval calibration requires one measured player's genuine reports"
        )
    if frame.window_id.duplicated().any():
        raise ValueError("Duplicate calibration windows")
    known = frame.loc[
        frame.pre_feedback_prediction.notna() & frame.pre_feedback_model_version.notna()
    ].copy()
    for field in ("session_completed_at", "label_available_at"):
        times = [pd.Timestamp(value) for value in known[field]]
        if any(pd.isna(t) or t.tzinfo is None for t in times):
            raise ValueError("Calibration availability times must be timezone-aware")
        known[field] = pd.to_datetime(times, utc=True)
    truth, prediction = (
        known.fatigue_0_10.to_numpy(float),
        known.pre_feedback_prediction.to_numpy(float),
    )
    if (
        not np.isfinite([truth, prediction]).all()
        or ((truth < 0) | (truth > 10) | (prediction < 0) | (prediction > 10)).any()
    ):
        raise ValueError("Calibration reports and forecasts must be finite on 0–10")
    known["_score"] = abs(truth - prediction)
    known["_available"] = known[["session_completed_at", "label_available_at"]].max(
        axis=1
    )
    sessions = (
        known.groupby("session_id")
        .agg(score=("_score", "max"), available=("_available", "max"))
        .sort_values(["available", "session_id"])
    )
    if before is not None:
        cutoff = pd.Timestamp(before)
        if pd.isna(cutoff) or cutoff.tzinfo is None:
            raise ValueError("Calibration cutoff must be timezone-aware")
        sessions = sessions.loc[sessions.available < cutoff]
    sessions = sessions.tail(window)
    state = score_quantile(
        sessions.score.to_numpy(),
        coverage=coverage,
        minimum_sessions=minimum_sessions,
        window=window,
    )
    ids = sessions.index.tolist()
    selected = known.loc[known.session_id.isin(ids)]
    return {
        **state,
        "score_definition": "maximum_absolute_saved_pre_answer_error_per_completed_session",
        "target": "player_reported_current_fatigue_0_10",
        "player_id": str(frame.player_id.iloc[0]),
        "source_session_ids": ids,
        "source_window_ids": selected.window_id.tolist(),
        "source_model_versions": sorted(
            set(selected.pre_feedback_model_version.astype(str))
        ),
        "latest_available_at": str(sessions.available.max()) if len(sessions) else None,
        "reports_without_saved_forecasts": len(frame) - len(known),
        "updated_model_independently_validated": False,
    }


def interval_from_metadata(
    prediction, calibration, *, diagnostic_flags=(), player_id=None
):
    """Render stored advisory calibration or leave it explicitly unavailable."""
    unavailable = {
        "available": False,
        "reason": "no_saved_interval_calibration",
        "coverage_guaranteed": False,
    }
    if not isinstance(calibration, dict):
        return unavailable
    if not calibration.get("available"):
        return {
            **unavailable,
            "reason": calibration.get("reason", unavailable["reason"]),
        }
    if player_id is not None and calibration.get("player_id") != str(player_id):
        return {**unavailable, "reason": "interval_player_mismatch"}
    if diagnostic_flags:
        return {**unavailable, "reason": "prediction_has_reliability_flags"}
    try:
        if calibration["method"] != "rolling_session_score_quantile":
            raise ValueError("Unknown interval calibration method")
        radius = float(calibration["radius_0_10"])
        coverage = float(calibration["nominal_coverage"])
        n = calibration["calibration_sessions"]
        minimum = calibration["minimum_sessions"]
        window = calibration["window_sessions"]
        if (
            calibration["schema_version"] != INTERVAL_VERSION
            or not np.isfinite(radius)
            or not 0 <= radius <= 10
        ):
            raise ValueError("Invalid interval calibration")
        if (
            any(
                not isinstance(v, (int, np.integer)) or isinstance(v, bool) or v < 1
                for v in (n, minimum, window)
            )
            or not minimum <= n <= window
            or not np.isfinite(coverage)
            or not 0 < coverage < 1
        ):
            raise ValueError("Invalid calibration counts or coverage")
        rank = math.ceil((n + 1) * coverage)
        if rank > n or rank != calibration["rank"]:
            raise ValueError("Inconsistent interval calibration")
        if calibration.get("target") != "player_reported_current_fatigue_0_10":
            raise ValueError("Incompatible interval target")
        if not np.isfinite(prediction) or not 0 <= prediction <= 10:
            raise ValueError("Invalid prediction")
    except (KeyError, TypeError, ValueError, OverflowError):
        return {**unavailable, "reason": "invalid_saved_interval_calibration"}
    state = {
        key: calibration[key]
        for key in (
            "schema_version",
            "method",
            "nominal_coverage",
            "calibration_sessions",
            "minimum_sessions",
            "window_sessions",
            "rank",
            "radius_0_10",
        )
    }
    return {
        **state,
        "available": True,
        "coverage_guaranteed": False,
        "calibrated_individual_probability": False,
        "lower_0_10": max(0.0, prediction - radius),
        "upper_0_10": min(10.0, prediction + radius),
        "source": "earlier_genuine_saved_forecasts",
        "updated_model_independently_validated": False,
    }
