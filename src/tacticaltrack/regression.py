"""Supervised report models with targets kept out of the feature vector."""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from tacticaltrack.hardware import (
    ALL_HARDWARE_FEATURES,
    HARDWARE_FEATURE_VERSION,
    MOTION_FEATURES,
    PERSONAL_WORKLOAD_FEATURE_VERSION,
    PERSONAL_WORKLOAD_FEATURES,
    SPRINT_BAND_SPEED_MPS,
)
from tacticaltrack.numerics import bounded_report_predictions, validate_feature_values


def train_report_model(
    dataset: Path, output: Path, *, task: str, provenance: dict | None = None
):
    if task not in {"session_exertion", "window_fatigue"}:
        raise ValueError("Unknown report-model task.")
    if output.exists():
        raise ValueError(f"Refusing to overwrite {output}; choose a new model path.")
    frame = pd.read_csv(dataset, dtype={"player_id": str, "session_id": str})
    target = "session_rpe_0_10" if task == "session_exertion" else "fatigue_0_10"
    required = ["player_id", "session_id", "source", target, *MOTION_FEATURES]
    if set(required) - set(frame):
        raise ValueError(f"Missing columns: {sorted(set(required) - set(frame))}")
    if len(frame) < 20 or frame[required].isna().any().any():
        raise ValueError(
            "At least 20 complete independent labeled examples are required."
        )
    if (
        frame[["player_id", "session_id"]]
        .apply(lambda col: col.str.strip().eq(""))
        .any()
        .any()
    ):
        raise ValueError("IDs must be nonblank.")
    if "source" in frame and not frame.source.eq("sensor").all():
        raise ValueError(
            "Report models require actual sensor measurements, not synthetic examples."
        )
    if (
        "sample_end_timestamp_s" in frame
        and frame.duplicated(
            ["player_id", "session_id", "sample_end_timestamp_s"]
        ).any()
    ):
        raise ValueError(
            "Duplicate reports for a player/session/window are not independent training examples."
        )
    if (
        "feature_version" in frame
        and not frame.feature_version.eq(HARDWARE_FEATURE_VERSION).all()
    ):
        raise ValueError("Report feature versions are incompatible.")
    y = pd.to_numeric(frame[target], errors="raise")
    if not y.between(0, 10).all():
        raise ValueError("Reports between 0 and 10 are required.")
    if y.nunique() < 3:
        raise ValueError(
            "Collect reports at multiple fatigue/exertion levels before training."
        )
    if frame.player_id.nunique() > 1:
        groups = frame.player_id
        split_by = "player"
        train_idx, test_idx = next(
            GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(
                frame, y, groups
            )
        )
    else:
        # Whole later sessions, never random nearby windows, test personalization.
        sessions = frame.session_id.drop_duplicates().tolist()
        if len(sessions) < 4:
            raise ValueError(
                "Personal training requires at least four independent chronological sessions."
            )
        test_sessions = set(sessions[-max(1, int(np.ceil(len(sessions) * 0.25))) :])
        train_idx = np.flatnonzero(~frame.session_id.isin(test_sessions))
        test_idx = np.flatnonzero(frame.session_id.isin(test_sessions))
        groups = frame.session_id
        split_by = "later_session_in_input_order"
    if min(len(train_idx), len(test_idx)) < 5:
        raise ValueError(
            "At least five labeled examples in both train and test splits are needed."
        )
    # Freeze sensor availability using TRAINING rows only. Looking at missing
    # test modalities before selecting inputs leaks information from the test.
    available_features = [
        *ALL_HARDWARE_FEATURES,
        *(PERSONAL_WORKLOAD_FEATURES if task == "window_fatigue" else []),
    ]
    columns = [
        name
        for name in available_features
        if name in frame and frame.iloc[train_idx][name].notna().all()
    ]
    x = frame[columns].apply(pd.to_numeric, errors="raise")
    if x.iloc[test_idx].isna().any().any():
        raise ValueError(
            "Held-out data lacks measurements required by the training feature contract."
        )
    if not np.isfinite(x.to_numpy()).all() or (x < 0).any().any():
        raise ValueError("Finite nonnegative features are required.")
    validate_feature_values(x)
    if "height_cm" in x and not x.height_cm.between(100, 250).all():
        raise ValueError("Height must be in cm, within the configured profile range.")
    if "weight_kg" in x and not x.weight_kg.between(25, 250).all():
        raise ValueError("Weight must be in kg, within the configured profile range.")
    if (
        task == "session_exertion"
        and frame.duplicated(["player_id", "session_id"]).any()
    ):
        raise ValueError(
            "Whole-session exertion requires one independent report per player/session."
        )
    model = RandomForestRegressor(
        n_estimators=250, max_depth=6, min_samples_leaf=3, random_state=42, n_jobs=1
    )
    model.fit(x.iloc[train_idx], y.iloc[train_idx])
    predicted = bounded_report_predictions(model, x.iloc[test_idx])
    truth = y.iloc[test_idx]
    baseline = DummyRegressor(strategy="mean").fit(x.iloc[train_idx], y.iloc[train_idx])
    baseline_mae = float(mean_absolute_error(truth, baseline.predict(x.iloc[test_idx])))
    mae = float(mean_absolute_error(truth, predicted))
    # Importance is diagnostic, not proof of causal effects or general accuracy.
    importance = permutation_importance(
        model,
        x.iloc[test_idx],
        truth,
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=42,
    )
    report = {
        "task": task,
        "target": target,
        "hardware_feature_version": HARDWARE_FEATURE_VERSION,
        "personal_workload_feature_version": PERSONAL_WORKLOAD_FEATURE_VERSION
        if any(c in PERSONAL_WORKLOAD_FEATURES for c in columns)
        else None,
        "sprint_band_speed_mps": SPRINT_BAND_SPEED_MPS,
        "player_ids": sorted(frame.player_id.unique().tolist()),
        "feature_names": columns,
        "excluded_unavailable_features": [
            c for c in available_features if c not in columns
        ],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "split_by": split_by,
        "train_groups": sorted(groups.iloc[train_idx].unique().tolist()),
        "test_groups": sorted(groups.iloc[test_idx].unique().tolist()),
        "mae_0_10": mae,
        "rmse_0_10": float(np.sqrt(mean_squared_error(truth, predicted))),
        "r2": float(r2_score(truth, predicted)),
        "mean_baseline_mae_0_10": baseline_mae,
        "beats_mean_baseline": bool(mae < baseline_mae),
        "model_feature_importance": dict(
            zip(columns, model.feature_importances_.tolist())
        ),
        "training_feature_ranges": {
            name: {
                "min": float(x.iloc[train_idx][name].min()),
                "max": float(x.iloc[train_idx][name].max()),
            }
            for name in columns
        },
        "test_permutation_importance_mae": dict(
            zip(columns, importance.importances_mean.tolist())
        ),
        "provenance": provenance or {"source": "locally_collected_sensor_reports"},
        "experimental_only": True,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metadata": report}, output)
    output.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    pd.DataFrame(
        {
            "player_id": frame.player_id.iloc[test_idx],
            "session_id": frame.session_id.iloc[test_idx],
            "reported": truth,
            "predicted": predicted,
        }
    ).to_csv(output.with_suffix(".heldout.csv"), index=False)
    return report


def _report_frame(artifact, features):
    missing = [
        name
        for name in artifact["metadata"]["feature_names"]
        if features.get(name) is None
    ]
    if missing:
        raise ValueError(
            f"This trained model requires unavailable measurements: {missing}"
        )
    return pd.DataFrame([features], columns=artifact["metadata"]["feature_names"])


def predict_report(artifact: dict, features: dict):
    frame = _report_frame(artifact, features)
    return float(bounded_report_predictions(artifact["model"], frame)[0])


def predict_report_with_reliability(artifact: dict, features: dict):
    """Advisory diagnostics and empirical ranges, never a promotion gate."""
    from tacticaltrack.fatigue_models import FatigueRegressor
    from tacticaltrack.uncertainty import interval_from_metadata

    frame = _report_frame(artifact, features)
    model = artifact["model"]
    if isinstance(model, FatigueRegressor):
        # The wrapper computes both the raw total and component diagnostics
        # from one pass over the same validated measurements.
        validate_feature_values(frame)
        details = model.prediction_diagnostics(frame)
        prediction = float(np.clip(details["raw_prediction"], 0, 10))
    else:
        prediction = float(bounded_report_predictions(model, frame)[0])
        if hasattr(model, "prediction_diagnostics"):
            details = model.prediction_diagnostics(frame)
        else:
            raw = float(np.asarray(model.predict(frame), float)[0])
            details = {"raw_prediction": raw, "prediction_clipped": raw < 0 or raw > 10}
    names = artifact["metadata"]["feature_names"]
    ranges = artifact["metadata"].get("training_feature_ranges")
    if not isinstance(ranges, dict):
        ranges = {}
    outside, unknown = [], []
    for name in names:
        bounds = ranges.get(name, {})
        try:
            low, high = float(bounds["min"]), float(bounds["max"])
            if not np.isfinite([low, high]).all() or low > high:
                raise ValueError("Invalid range")
        except (KeyError, TypeError, ValueError, OverflowError):
            unknown.append(name)
            continue
        if not low <= features[name] <= high:
            outside.append(name)
    flags = []
    if outside:
        flags.append("outside_training_range")
    if unknown:
        flags.append("training_ranges_unavailable")
    if details.get("component_gap_0_10", 0) > 2:
        flags.append("component_disagreement")
    if details.get("clipped_components"):
        flags.append("component_clipping")
    if details.get("prediction_clipped"):
        flags.append("prediction_clipping")
    return prediction, {
        "available": True,
        "status": "flags_present" if flags else "no_diagnostic_flags",
        "flags": flags,
        "calibrated_confidence": False,
        "outside_training_range": outside,
        "training_ranges_unavailable": unknown,
        "component_diagnostics_available": "component_gap_0_10" in details,
        "component_disagreement_threshold_0_10": 2.0,
        "prediction_interval": interval_from_metadata(
            prediction,
            artifact["metadata"].get("prediction_interval_calibration"),
            diagnostic_flags=flags,
            player_id=artifact["metadata"].get("player_id"),
        ),
        **details,
    }


def explain_report(artifact: dict, features: dict) -> dict:
    """Expose the actual forest arithmetic, rather than inventing fatigue weights."""
    model = artifact["model"]
    names = artifact["metadata"]["feature_names"]
    if hasattr(model, "explain"):
        return model.explain(pd.DataFrame([features], columns=names))
    if not hasattr(model, "estimators_"):
        return {
            "available": False,
            "reason": "This model has no inspectable regression trees.",
        }
    vector = np.asarray([[features[name] for name in names]], dtype=np.float32)
    values = [float(tree.predict(vector)[0]) for tree in model.estimators_]
    leaf_ids = [int(tree.apply(vector)[0]) for tree in model.estimators_]
    first = model.estimators_[0]
    path = []
    for node in first.decision_path(vector).indices:
        index = first.tree_.feature[node]
        if index < 0:
            continue
        threshold = float(first.tree_.threshold[node])
        actual = float(vector[0, index])
        path.append(
            {
                "feature": names[index],
                "value": actual,
                "condition": "<=" if actual <= threshold else ">",
                "threshold": threshold,
            }
        )
    return {
        "available": True,
        "equation": "fatigue(x) = clip(sum(T_t(x)) / number_of_trees, 0, 10)",
        "leaf_equation": "T_t(x) = sum(w_i * reported_fatigue_i) / sum(w_i) in the selected leaf",
        "tree_count": len(values),
        "tree_predictions": values,
        "leaf_ids": leaf_ids,
        "sum_tree_predictions": float(sum(values)),
        "mean_tree_prediction": float(np.mean(values)),
        "first_tree_path": path,
        "feature_importances": dict(zip(names, map(float, model.feature_importances_))),
    }


def replay_public_evaluation(artifact, data_path):
    if artifact is None or not Path(data_path).exists():
        return {
            "status": "unavailable",
            "reason": "Public artifact or cached source feature CSV is unavailable.",
        }
    meta = artifact["metadata"]
    if (
        meta.get("task") != "session_exertion"
        or meta.get("split_by") != "player"
        or not meta.get("test_groups")
    ):
        return {
            "status": "unavailable",
            "reason": "This artifact has no original player-held-out replay contract.",
        }
    if set(meta.get("train_groups", [])) & set(meta["test_groups"]):
        raise ValueError("Public evaluation has overlapping train/test players.")
    frame = pd.read_csv(data_path, dtype={"player_id": str, "session_id": str})
    heldout = frame.loc[frame.player_id.isin(meta["test_groups"])]
    if len(heldout) != meta["test_rows"]:
        raise ValueError("Cached source rows do not match the saved public evaluation.")
    prediction = bounded_report_predictions(
        artifact["model"], heldout[meta["feature_names"]]
    )
    if not heldout.session_rpe_0_10.between(0, 10).all():
        raise ValueError(
            "Public replay requires finite reported exertion between 0 and 10."
        )
    error = np.abs(prediction - heldout.session_rpe_0_10.to_numpy())
    score = float(error.mean())
    return {
        "status": "passed" if np.isclose(score, meta["mae_0_10"]) else "failed",
        "mae_0_10": score,
        "saved_mae_0_10": meta["mae_0_10"],
        "baseline_mae_0_10": meta["mean_baseline_mae_0_10"],
        "target": "completed_session_exertion_not_current_fatigue",
        "independent_new_evaluation": False,
        "description": "Replay of the original saved public-data test; not new evidence of accuracy.",
        "predictions": [
            {
                "session_id": str(row.session_id),
                "reported": float(row.session_rpe_0_10),
                "predicted": float(value),
            }
            for (_, row), value in zip(heldout.iterrows(), prediction)
        ],
    }
