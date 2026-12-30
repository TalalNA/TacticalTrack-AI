"""Real-data-only running experiments, isolated from every serving model/store.

Bath: recorded Borg 6–20 ratings during incremental running. Hold out each
participant from the shared fit. For adaptation, use first three rated stages,
skip the next, and evaluate later stages. This is within-test adaptation, not
prospective validation across days. Never use the final achieved speed, VO2max,
test-end HRmax, exhaustion time, future RPE or participant ID as predictors.

UCD: classify protocol-defined fatigued/non-fatigued strides. Hold out entire
runners; never randomly split strides from one person across training and test.
These tasks have different targets and inputs from deployed current fatigue.
"""

import argparse
import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_historical_sessions import tree_outputs, tree_weights
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import SVC, SVR

from tacticaltrack.fatigue_models import (
    SessionScaler,
    algorithms,
    estimator,
    fit_estimator,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/public/running-real"
NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
INPUTS = ["speed_kmh", "height_cm", "weight_kg"]
EXTRA = ["age", "weekly_km", "running_days_per_week"]


def bath_records(path):
    """Read the source xlsx with stdlib XML, without executing downloaded code."""
    with zipfile.ZipFile(path) as outer:
        with zipfile.ZipFile(
            io.BytesIO(outer.read("data/MasterDataSheet.xlsx"))
        ) as workbook:
            strings = []
            if "xl/sharedStrings.xml" in workbook.namelist():
                strings = [
                    "".join(e.itertext())
                    for e in ET.fromstring(
                        workbook.read("xl/sharedStrings.xml")
                    ).findall("s:si", NS)
                ]
            sheet = ET.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
            rows = []
            for source in sheet.findall("s:sheetData/s:row", NS):
                row = {}
                for cell in source.findall("s:c", NS):
                    key = re.sub(r"\d", "", cell.attrib["r"])
                    value, inline = cell.find("s:v", NS), cell.find("s:is", NS)
                    if value is not None:
                        row[key] = (
                            strings[int(value.text)]
                            if cell.attrib.get("t") == "s"
                            else value.text
                        )
                    elif inline is not None:
                        row[key] = "".join(inline.itertext())
                rows.append(row)
    header = next(row for row in rows if "Participant" in row.values())
    records = []
    for raw in rows:
        row = {header[k]: value for k, value in raw.items() if k in header}
        if not re.fullmatch(r"P\d+", row.get("Participant", "")):
            continue
        for speed in range(10, 26):
            label = row.get(f"RPE{speed}")
            if label is None:
                continue
            record = {
                "participant": row["Participant"],
                "speed_kmh": float(speed),
                "height_cm": float(row["Height"]) * 100,
                "weight_kg": float(row["Mass"]),
                "age": float(row["Age"]),
                "weekly_km": float(row["KmAWeek"]),
                "running_days_per_week": float(row["RunningDaysAWeek"]),
                "rpe_6_20": float(label),
            }
            if (
                not np.isfinite(
                    [record[c] for c in INPUTS + EXTRA + ["rpe_6_20"]]
                ).all()
                or not 6 <= record["rpe_6_20"] <= 20
            ):
                raise ValueError("Invalid observed Bath measurements or RPE.")
            records.append(record)
    frame = pd.DataFrame(records).sort_values(["participant", "speed_kmh"])
    if frame.duplicated(["participant", "speed_kmh"]).any():
        raise ValueError("Duplicate runner/speed observations.")
    return frame


def adaptation_split(frame):
    """Require six stages: 3 personal labels, 1 gap stage, >=2 test stages."""
    ordered = frame.sort_values("speed_kmh")
    if len(ordered) < 6:
        return None
    return ordered.iloc[:3], ordered.iloc[4:]


def personal_speed_trend(calibration, test):
    """A simple extrapolation control using only earlier personal answers."""
    x = np.c_[np.ones(len(calibration)), calibration.speed_kmh]
    coefficients = np.linalg.lstsq(x, calibration.rpe_6_20, rcond=None)[0]
    return np.c_[np.ones(len(test)), test.speed_kmh] @ coefficients


def regression_summary(rows):
    frame = pd.DataFrame(rows)
    scores = []
    for method, values in frame.groupby("method"):
        error = values.predicted - values.reported
        by_runner = values.assign(
            abs_error=abs(error),
            squared_error=error**2,
            within_one=abs(error) <= 1,
            bias=error,
        ).groupby("participant")
        scores.append(
            {
                "method": method,
                "mae_rpe_points": float(by_runner.abs_error.mean().mean()),
                "rmse_rpe_points": float(
                    np.sqrt(by_runner.squared_error.mean().mean())
                ),
                "within_one_point_fraction": float(by_runner.within_one.mean().mean()),
                "bias_rpe_points": float(by_runner.bias.mean().mean()),
                "participants": values.participant.nunique(),
                "observations": len(values),
                "per_participant_mae": by_runner.abs_error.mean().to_dict(),
            }
        )
    return sorted(scores, key=lambda row: row["mae_rpe_points"])


def save_predictions(rows, method, test, prediction):
    prediction = np.asarray(prediction, float)
    if prediction.shape != (len(test),) or not np.isfinite(prediction).all():
        raise ValueError("Invalid RPE prediction.")
    for (_, row), value in zip(test.iterrows(), np.clip(prediction, 6, 20)):
        rows.append(
            {
                "method": method,
                "participant": row.participant,
                "speed_kmh": float(row.speed_kmh),
                "reported": float(row.rpe_6_20),
                "predicted": float(value),
            }
        )


def correction(calibration, test, columns, residual):
    scaler = SessionScaler().fit(calibration[columns])
    z, zt = scaler.transform(calibration[columns]), scaler.transform(test[columns])
    z, zt = np.c_[np.ones(len(z)), z], np.c_[np.ones(len(zt)), zt]
    return (
        Ridge(alpha=4, fit_intercept=False)
        .fit(z, residual, sample_weight=np.full(len(z), 1 / len(z)))
        .predict(zt)
    )


def benchmark_bath(frame, columns):
    cold, adapted, folds = [], [], []
    people = sorted(frame.participant.unique())
    for index, participant in enumerate(people):
        training = frame.loc[frame.participant != participant]
        target = frame.loc[frame.participant == participant].sort_values("speed_kmh")
        assert participant not in set(training.participant)
        weights = (
            1 / training.groupby("participant").participant.transform("size").to_numpy()
        )
        x, y, xt = training[columns], training.rpe_6_20, target[columns]
        baseline = np.average(y, weights=weights)
        predictions = {"shared_mean": np.full(len(target), baseline)}
        models = {}
        for algorithm in algorithms():
            models[algorithm] = fit_estimator(estimator(algorithm), x, y, weights)
            predictions[algorithm + "/shared"] = models[algorithm].predict(xt)
        scaler = SessionScaler().fit(x, sample_weight=weights)
        z, zt = scaler.transform(x), scaler.transform(xt)
        # Fixed kernels/settings. No target runner's answers tune these models.
        gp = GaussianProcessRegressor(
            kernel=RationalQuadratic(length_scale=1, alpha=1),
            alpha=0.5 / weights,
            optimizer=None,
            normalize_y=True,
            random_state=42,
        ).fit(z, y)
        svr = SVR(C=4, epsilon=0.2).fit(z, y, sample_weight=weights)
        predictions["gaussian_process/shared"] = gp.predict(zt)
        predictions["svr/shared"] = svr.predict(zt)
        spline = SplineTransformer(n_knots=4, degree=2, extrapolation="linear").fit(x)
        spline_model = Ridge(alpha=4).fit(spline.transform(x), y, sample_weight=weights)
        predictions["spline_ridge/shared"] = spline_model.predict(spline.transform(xt))
        for method, values in predictions.items():
            save_predictions(cold, method, target, values)
        split = adaptation_split(target)
        if split is not None:
            calibration, test = split
            test_positions = target.index.get_indexer(test.index)
            folds.append(
                {
                    "participant": participant,
                    "donor_participants": training.participant.nunique(),
                    "calibration_speeds_kmh": calibration.speed_kmh.tolist(),
                    "test_speeds_kmh": test.speed_kmh.tolist(),
                    "calibration_answers": calibration.rpe_6_20.tolist(),
                }
            )
            for method, values in predictions.items():
                save_predictions(adapted, method, test, values[test_positions])
            save_predictions(
                adapted,
                "personal_mean",
                test,
                np.full(len(test), calibration.rpe_6_20.mean()),
            )
            save_predictions(
                adapted,
                "personal_last_answer",
                test,
                np.full(len(test), calibration.rpe_6_20.iloc[-1]),
            )
            save_predictions(
                adapted,
                "personal_linear_speed_trend",
                test,
                personal_speed_trend(calibration, test),
            )
            for algorithm in ["ridge", "random_forest"]:
                model = fit_estimator(
                    estimator(algorithm),
                    calibration[columns],
                    calibration.rpe_6_20,
                    np.full(len(calibration), 1 / len(calibration)),
                )
                save_predictions(
                    adapted,
                    algorithm + "/personal_only",
                    test,
                    model.predict(test[columns]),
                )
            for algorithm, model in models.items():
                residual = calibration.rpe_6_20.to_numpy() - model.predict(
                    calibration[columns]
                )
                delta = correction(calibration, test, columns, residual)
                base = model.predict(test[columns])
                save_predictions(
                    adapted,
                    algorithm + "/shared_personal_correction",
                    test,
                    base + delta,
                )
                if algorithm != "random_forest":
                    continue
                cal_trees = tree_outputs(model, calibration[columns])
                test_trees = tree_outputs(model, test[columns])
                w = tree_weights(
                    cal_trees, calibration.rpe_6_20, np.ones(len(calibration))
                )
                weighted = test_trees @ w
                save_predictions(
                    adapted, "random_forest/personal_tree_weights", test, weighted
                )
                delta = correction(
                    calibration,
                    test,
                    columns,
                    calibration.rpe_6_20.to_numpy() - cal_trees @ w,
                )
                save_predictions(
                    adapted,
                    "random_forest/tree_weights_plus_correction",
                    test,
                    weighted + delta,
                )
        if (index + 1) % 10 == 0:
            print(
                f"Bath {len(columns)} inputs: {index + 1}/{len(people)} runners complete",
                flush=True,
            )
    return {
        "feature_names": columns,
        "cold_start": regression_summary(cold),
        "adapted": regression_summary(adapted),
        "folds": folds,
        "cold_predictions": cold,
        "adapted_predictions": adapted,
    }


def stride_features(signal):
    values = np.asarray(signal, float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Stride signals must be a finite matrix.")
    quantiles = np.quantile(values, [0.1, 0.25, 0.5, 0.75, 0.9], axis=1).T
    features = np.c_[
        values.mean(axis=1),
        values.std(axis=1),
        values.min(axis=1),
        values.max(axis=1),
        np.sqrt((values**2).mean(axis=1)),
        quantiles,
        np.abs(np.diff(values, axis=1)).mean(axis=1),
        skew(values, axis=1),
        kurtosis(values, axis=1),
    ]
    if not np.isfinite(features).all():
        raise ValueError("Undefined stride features.")
    return features


def benchmark_ucd(path):
    raw = pd.read_csv(path, header=None)
    if not set(raw[1]).issubset({"F", "NF"}):
        raise ValueError("Unexpected UCD labels.")
    participants = raw[0].to_numpy()
    target = (raw[1] == "F").astype(int).to_numpy()
    x = stride_features(raw.iloc[:, 2:].to_numpy(float))
    predictions = []
    for participant in sorted(set(participants)):
        train, test = participants != participant, participants == participant
        # Give each training runner equal total influence.
        _, count = np.unique(participants[train], return_counts=True)
        counts = dict(zip(sorted(set(participants[train])), count))
        weights = np.array([1 / counts[p] for p in participants[train]])
        weights *= len(weights) / weights.sum()
        models = {
            "random_forest": RandomForestClassifier(
                n_estimators=250,
                max_depth=6,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=1,
            ),
            "logistic": make_pipeline(
                StandardScaler(), LogisticRegression(C=1, max_iter=2000)
            ),
            "svc_rbf": make_pipeline(StandardScaler(), SVC(C=4)),
        }
        if "catboost" in algorithms():
            from catboost import CatBoostClassifier

            models["catboost"] = CatBoostClassifier(
                iterations=250,
                depth=4,
                learning_rate=0.04,
                l2_leaf_reg=5,
                random_seed=42,
                thread_count=1,
                verbose=False,
                allow_writing_files=False,
            )
        if "xgboost" in algorithms():
            from xgboost import XGBClassifier

            models["xgboost"] = XGBClassifier(
                n_estimators=250,
                max_depth=3,
                learning_rate=0.04,
                min_child_weight=0.25,
                reg_lambda=5,
                tree_method="hist",
                random_state=42,
                n_jobs=1,
            )
        for name, model in models.items():
            if name in {"logistic", "svc_rbf"}:
                final = list(model.named_steps)[-1]
                model.fit(
                    x[train], target[train], **{final + "__sample_weight": weights}
                )
                score = model.decision_function(x[test])
            else:
                model.fit(x[train], target[train], sample_weight=weights)
                score = model.predict_proba(x[test])[:, 1]
            predicted = model.predict(x[test])
            predictions.append(
                {
                    "method": name,
                    "participant": int(participant),
                    "strides": int(test.sum()),
                    "balanced_accuracy": float(
                        balanced_accuracy_score(target[test], predicted)
                    ),
                    "fatigue_recall": float(recall_score(target[test], predicted)),
                    "nonfatigue_recall": float(
                        recall_score(target[test], predicted, pos_label=0)
                    ),
                    "auc": float(roc_auc_score(target[test], score)),
                }
            )
        print(f"UCD held-out runner {participant} complete", flush=True)
    summaries = []
    for name, rows in pd.DataFrame(predictions).groupby("method"):
        summaries.append(
            {
                "method": name,
                **{
                    k: float(rows[k].mean())
                    for k in [
                        "balanced_accuracy",
                        "fatigue_recall",
                        "nonfatigue_recall",
                        "auc",
                    ]
                },
                "participants": len(rows),
            }
        )
    return {
        "participants": len(set(participants)),
        "strides": len(raw),
        "resampled_points_per_stride": raw.shape[1] - 2,
        "feature_count": x.shape[1],
        "evaluation": "leave_one_entire_runner_out; macro average over runners",
        "target": "protocol-defined fatigued vs non-fatigued; not a 0–10 score",
        "results": summaries,
        "per_runner_results": predictions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = bath_records(DATA / "bath-data.zip")
    frame.to_csv(DATA / "bath-stage-rpe.csv", index=False)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "real_data_only": True,
        "sources": {
            "bath": "https://doi.org/10.15125/BATH-01550",
            "ucd": "https://doi.org/10.5281/zenodo.7997851",
        },
        "input_sha256": {
            name: hashlib.sha256((DATA / name).read_bytes()).hexdigest()
            for name in ["bath-data.zip", "running-accel-mag.csv"]
        },
        "bath_participants": frame.participant.nunique(),
        "bath_observations": len(frame),
        "bath_target": "recorded perceived exertion, Borg 6–20; not current fatigue 0–10",
        "fixed_settings": True,
        "aggregation": "equal weight per runner",
        "limitations": [
            "Within-test adaptation does not establish accuracy on a future independent session.",
            "Bath donor acquisition dates are unavailable; LOSO is cohort generalization, not a historical deployment replay.",
            "No raw distance, sprint duration or device IMU has been invented to fill missing Bath columns.",
            "UCD labels are pre/post intervention, not subjective 0–10 reports.",
            "These are isolated research models using available inputs, not tests of the exact deployed full sensor contract.",
            "Model parameters fixed in advance; no hyperparameter tuning or winner promotion.",
            "The source stride resampling is retained; no claim to reproduce the original paper's full pipeline.",
        ],
        "bath_hardware_overlap": benchmark_bath(frame, INPUTS),
        "bath_with_training_context": benchmark_bath(frame, INPUTS + EXTRA),
        "ucd": benchmark_ucd(DATA / "running-accel-mag.csv"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Saved real-only report:", args.output, flush=True)


if __name__ == "__main__":
    main()
