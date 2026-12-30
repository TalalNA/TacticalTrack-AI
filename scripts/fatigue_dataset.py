"""Load and score the research fatigue dataset without mixing instruments.

Model inputs always come from a declared feature list. Targets retain their
native scales. Endpoint conversion to 0–10 is a metric unit conversion only,
not a claim that different questionnaires measure the same fatigue construct.
"""

import argparse
import json
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def scale_position(values, spec):
    values = np.asarray(values, dtype=float)
    low, high = spec["native_min"], spec["native_max"]
    if not np.isfinite(values).all() or ((values < low) | (values > high)).any():
        raise ValueError("Expected finite values inside the track's native scale")
    position = (values - low) * 10 / (high - low)
    return position if spec["higher_native_means_more_fatigue"] else 10 - position


def safe_day_before_report(report_time):
    """Latest complete naive-clock day earlier under UTC offsets -12..+14.

    A day ending at local midnight could end as late as noon UTC. This does not
    infer the source timezone or validate device upload/processing latency.
    """
    report = pd.Timestamp(report_time)
    if report.tzinfo is None:
        raise ValueError("Report time must have an explicit timezone")
    utc = report.tz_convert("UTC").to_pydatetime()
    day = (utc - timedelta(hours=12)).date() - timedelta(days=1)
    upper_end = datetime.combine(day + timedelta(days=1), time(12), timezone.utc)
    if upper_end >= utc:
        day -= timedelta(days=1)
        upper_end -= timedelta(days=1)
    assert upper_end < utc
    return pd.Timestamp(day), pd.Timestamp(upper_end)


def assign_personal_splits(observations, track_test_rounding=None):
    """Reserve later complete visits/days for each person independently."""
    result = observations.copy()
    for key, original in [
        ("session_order_start", "session_start_utc"),
        ("session_order_end", "session_end_utc"),
        ("report_order", "report_time_utc"),
    ]:
        if key not in result:
            result[key] = result[original]
        else:
            result[key] = result[key].fillna(result[original])
    result["split"] = "insufficient_sessions"
    result["inner_split"] = "unavailable"
    result["benchmark_eligible"] = False
    folds = []
    for (track, participant), group in result.groupby(["track_id", "participant_id"]):
        visits = (
            group[["session_id", "session_order_start", "session_order_end"]]
            .drop_duplicates()
            .sort_values("session_order_start")
        )
        if visits.session_id.duplicated().any():
            raise ValueError("Inconsistent session boundaries")
        starts = pd.to_datetime(visits.session_order_start, utc=True)
        ends = pd.to_datetime(visits.session_order_end, utc=True)
        if (
            starts.isna().any()
            or ends.isna().any()
            or (ends < starts).any()
            or any(ends.iloc[i] >= starts.iloc[i + 1] for i in range(len(visits) - 1))
        ):
            raise ValueError("Personal sessions overlap or are out of order")
        if len(visits) < 3:
            continue
        rounding = (track_test_rounding or {}).get(track, "ceil")
        if rounding not in ("ceil", "floor"):
            raise ValueError("Unknown outer test rounding")
        count = max(
            1, int((np.floor if rounding == "floor" else np.ceil)(len(visits) * 0.2))
        )
        train_ids = visits.session_id.iloc[:-count].tolist()
        test_ids = visits.session_id.iloc[-count:].tolist()
        validation_count = max(1, int(np.ceil(len(train_ids) * 0.2)))
        inner_train = train_ids[:-validation_count]
        inner_validation = train_ids[-validation_count:]
        if not inner_train:
            continue
        local = group.index
        result.loc[local, "benchmark_eligible"] = True
        result.loc[local, "split"] = np.where(
            group.session_id.isin(train_ids), "train", "test"
        )
        result.loc[group.index[group.session_id.isin(inner_train)], "inner_split"] = (
            "train"
        )
        result.loc[
            group.index[group.session_id.isin(inner_validation)], "inner_split"
        ] = "validation"
        result.loc[group.index[group.session_id.isin(test_ids)], "inner_split"] = (
            "outer_test_do_not_tune"
        )
        folds.append(
            {
                "track_id": track,
                "participant_id": participant,
                "train_session_ids": train_ids,
                "test_session_ids": test_ids,
                "inner_train_session_ids": inner_train,
                "inner_validation_session_ids": inner_validation,
                "train_reports": int(group.session_id.isin(train_ids).sum()),
                "test_reports": int(group.session_id.isin(test_ids).sum()),
            }
        )
    result["session_weight"] = 1 / result.groupby(
        ["track_id", "participant_id", "session_id"]
    ).sample_id.transform("size")
    return result, folds


def read_package(path):
    path = Path(path)
    schema = json.loads((path / "schema.json").read_text())
    frame = pd.read_csv(
        path / "observations.csv",
        dtype={"participant_id": str, "session_id": str, "sample_id": str},
    )
    if frame.sample_id.duplicated().any():
        raise ValueError("Duplicate sample IDs")
    for key, original in [
        ("session_order_start", "session_start_utc"),
        ("session_order_end", "session_end_utc"),
        ("report_order", "report_time_utc"),
    ]:
        if key not in frame:
            frame[key] = frame[original]
        else:
            frame[key] = frame[key].fillna(frame[original])
    return frame, schema


def load_personal_problem(path, track_id, participant_id, profile="motion"):
    frame, schema = read_package(path)
    spec = schema["tracks"][track_id]
    if profile not in spec["feature_profiles"]:
        raise ValueError("Unknown feature profile")
    local = frame.loc[
        frame.track_id.eq(track_id)
        & frame.participant_id.eq(participant_id)
        & frame.benchmark_eligible
    ].copy()
    if local.empty or not {"train", "test"}.issubset(set(local.split)):
        raise ValueError("This person has no eligible same-person chronological split")
    features = spec["feature_profiles"][profile]
    train = local.loc[local.split.eq("train")].sort_values(
        ["session_order_start", "report_order"]
    )
    test = local.loc[local.split.eq("test")].sort_values(
        ["session_order_start", "report_order"]
    )
    return {
        "track_id": track_id,
        "participant_id": participant_id,
        "feature_names": features,
        "track_spec": spec,
        "X_train": train[features].copy(),
        "y_train_native": train.target_native.copy(),
        "X_test": test[features].copy(),
        "y_test_native": test.target_native.copy(),
        "train_metadata": train[
            ["sample_id", "session_id", "inner_split", "session_weight"]
        ].copy(),
        "test_metadata": test[["sample_id", "session_id", "session_weight"]].copy(),
    }


def score_frame(frame, predictions_native, spec):
    """Equal total weight per session, then equal influence per person."""
    if frame.empty or ("track_id" in frame and frame.track_id.nunique() != 1):
        raise ValueError("Score exactly one nonempty native-target track")
    truth = frame.target_native.to_numpy(float)
    predictions = np.asarray(predictions_native, float)
    if predictions.shape != truth.shape:
        raise ValueError("Prediction shape does not match report rows")
    actual_position = scale_position(truth, spec)
    predicted_position = scale_position(predictions, spec)
    errors = predicted_position - actual_position
    native_error = predictions - truth
    per_person = []
    for participant, positions in (
        frame.reset_index(drop=True).groupby("participant_id").indices.items()
    ):
        local = frame.iloc[positions]
        counts = local.groupby("session_id").sample_id.transform("size").to_numpy(float)
        weights = 1 / counts
        error = errors[positions]
        raw_error = native_error[positions]
        high = actual_position[positions] > 6
        per_person.append(
            {
                "participant_id": str(participant),
                "mae_native": float(np.average(abs(raw_error), weights=weights)),
                "rmse_native": float(
                    np.sqrt(np.average(raw_error**2, weights=weights))
                ),
                "bias_native": float(np.average(raw_error, weights=weights)),
                "mae_scale_points_0_10": float(np.average(abs(error), weights=weights)),
                "mse_scale_points": float(np.average(error**2, weights=weights)),
                "within_one_scale_point_fraction": float(
                    np.average(abs(error) <= 1, weights=weights)
                ),
                "bias_scale_points_0_10": float(np.average(error, weights=weights)),
                "high_report_underestimated_over_one_scale_point_fraction": float(
                    np.average(error[high] < -1, weights=weights[high])
                )
                if high.any()
                else None,
                "reports": len(local),
                "sessions": local.session_id.nunique(),
            }
        )
    severe = [
        p["high_report_underestimated_over_one_scale_point_fraction"]
        for p in per_person
        if p["high_report_underestimated_over_one_scale_point_fraction"] is not None
    ]
    return {
        "native_units": spec["native_scale_name"],
        "mae_native": float(np.mean([p["mae_native"] for p in per_person])),
        "rmse_native": float(
            np.sqrt(np.mean([p["rmse_native"] ** 2 for p in per_person]))
        ),
        "bias_native": float(np.mean([p["bias_native"] for p in per_person])),
        "mae_scale_points_0_10": float(
            np.mean([p["mae_scale_points_0_10"] for p in per_person])
        ),
        "rmse_scale_points_0_10": float(
            np.sqrt(np.mean([p["mse_scale_points"] for p in per_person]))
        ),
        "bias_scale_points_0_10": float(
            np.mean([p["bias_scale_points_0_10"] for p in per_person])
        ),
        "within_one_scale_point_fraction": float(
            np.mean([p["within_one_scale_point_fraction"] for p in per_person])
        ),
        "high_report_underestimated_over_one_scale_point_fraction": float(
            np.mean(severe)
        )
        if severe
        else None,
        "high_report_count": int((actual_position > 6).sum()),
        "participants": len(per_person),
        "reports": len(frame),
        "aggregation": "equal_weight_per_session_then_equal_weight_per_person",
        "per_person": per_person,
        "limitation": "0–10 values express position on this instrument only; do not pool scores across tracks or call them validated live-fatigue accuracy.",
    }


def score_predictions(path, predictions, track_id):
    frame, schema = read_package(path)
    expected = frame.loc[
        frame.track_id.eq(track_id) & frame.split.eq("test") & frame.benchmark_eligible
    ].copy()
    if expected.empty:
        raise ValueError("Track has no eligible outer test reports")
    required = {"sample_id", "prediction_native"}
    if (
        not required.issubset(predictions.columns)
        or predictions.sample_id.duplicated().any()
    ):
        raise ValueError(
            "Require one unique sample_id and prediction_native per test report"
        )
    if set(predictions.sample_id) != set(expected.sample_id):
        raise ValueError(
            "Prediction coverage must exactly match this track's complete outer test; no missing, extra, or other-track rows"
        )
    joined = expected.merge(
        predictions[list(required)], on="sample_id", validate="one_to_one"
    )
    return {
        "track_id": track_id,
        **score_frame(joined, joined.prediction_native, schema["tracks"][track_id]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--track")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.predictions:
        if not args.track:
            parser.error("--track is required to score predictions")
        result = score_predictions(
            args.dataset,
            pd.read_csv(args.predictions, dtype={"sample_id": str}),
            args.track,
        )
    else:
        result = json.loads((args.dataset / "manifest.json").read_text())["summary"]
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
