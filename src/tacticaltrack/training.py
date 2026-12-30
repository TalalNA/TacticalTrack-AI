"""Train only on externally labeled features; hold out complete players."""

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tacticaltrack.features import FEATURE_NAMES, FEATURE_VERSION, LABELS


def train(
    dataset: Path, output: Path, *, data_kind: str, algorithm: str = "random-forest"
) -> dict:
    if data_kind not in {"real", "synthetic"}:
        raise ValueError("data_kind must explicitly be real or synthetic.")
    if algorithm not in {"random-forest", "svm"}:
        raise ValueError("Unknown algorithm.")
    frame = pd.read_csv(dataset, dtype={"player_id": str, "session_id": str})
    required = ["player_id", "session_id", "label", *FEATURE_NAMES]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    if frame[required].isna().any().any() or frame.empty:
        raise ValueError("Training data must contain non-empty, complete rows.")
    if "data_kind" in frame and not frame.data_kind.eq(data_kind).all():
        raise ValueError(
            "CSV data_kind does not match the declared training provenance."
        )
    if (
        frame[["player_id", "session_id"]]
        .apply(lambda col: col.str.strip().eq(""))
        .any()
        .any()
    ):
        raise ValueError("Player and session IDs must be non-blank.")
    if set(frame.label) != set(LABELS):
        raise ValueError(f"Training data must contain exactly these labels: {LABELS}")
    x = frame[FEATURE_NAMES].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(x.to_numpy()).all() or (x < 0).any().any():
        raise ValueError("Features must be finite, nonnegative values.")
    for column in ["high_intensity_run_ratio", "high_intensity_acceleration_ratio"]:
        if (x[column] > 1).any():
            raise ValueError(f"{column} must be between 0 and 1.")
    if (
        not x.height_cm.between(100, 250).all()
        or not x.weight_kg.between(25, 250).all()
    ):
        raise ValueError("Invalid height_cm or weight_kg.")
    split_by = "player" if frame.player_id.nunique() > 1 else "session"
    groups = frame.player_id if split_by == "player" else frame.session_id
    if groups.nunique() < 2:
        raise ValueError(
            "One-player training requires at least two independently labeled sessions."
        )
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(x, frame.label, groups=groups))
    for name, indices in [("training", train_idx), ("test", test_idx)]:
        if set(frame.label.iloc[indices]) != set(LABELS):
            raise ValueError(
                f"The {name} split lacks a class. Collect more labeled player sessions."
            )
    model = (
        RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        if algorithm == "random-forest"
        else make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
    )
    model.fit(x.iloc[train_idx], frame.label.iloc[train_idx])
    predicted = model.predict(x.iloc[test_idx])
    truth = frame.label.iloc[test_idx]
    report = {
        "data_kind": data_kind,
        "algorithm": algorithm,
        "feature_version": FEATURE_VERSION,
        "feature_names": FEATURE_NAMES,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "train_players": sorted(frame.player_id.iloc[train_idx].unique().tolist()),
        "test_players": sorted(frame.player_id.iloc[test_idx].unique().tolist()),
        "split_by": split_by,
        "train_groups": sorted(groups.iloc[train_idx].unique().tolist()),
        "test_groups": sorted(groups.iloc[test_idx].unique().tolist()),
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(
            f1_score(truth, predicted, labels=LABELS, average="macro", zero_division=0)
        ),
        "class_order": LABELS,
        "confusion_matrix": confusion_matrix(truth, predicted, labels=LABELS).tolist(),
        "classification_report": classification_report(
            truth, predicted, labels=LABELS, output_dict=True, zero_division=0
        ),
    }
    # Save the evaluated model without refitting on the held-out players.
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "metadata": report}, output)
    output.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
