"""Real running calibration-prefix sweep; no uncalibrated-player predictions.

Compare fixed 10/20/30/40/50% chronological prefixes with each runner's own
later recorded RPE. Percentages refer to rating counts, not elapsed time. Round
up to whole ratings; disclose actual counts. Also score the same final half
at every percentage to avoid confusing extra training with an easier test set.
The source is an incremental test, not independent later-day sessions.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from benchmark_historical_sessions import tree_outputs
from benchmark_real_running import (
    DATA,
    INPUTS,
    bath_records,
    correction,
    personal_speed_trend,
    regression_summary,
    save_predictions,
)
from scipy.optimize import brentq
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic
from sklearn.svm import SVR

from tacticaltrack.fatigue_models import (
    SessionScaler,
    algorithms,
    estimator,
    fit_estimator,
)

FRACTIONS = (0.1, 0.2, 0.3, 0.4, 0.5)


def prefix_split(frame, fraction):
    if not 0 < fraction <= 0.5:
        raise ValueError("Calibration fraction must be positive and at most one half.")
    ordered = frame.sort_values("speed_kmh")
    if len(ordered) < 2 or ordered.speed_kmh.duplicated().any():
        raise ValueError("Need distinct chronological stages for a train/test split.")
    count = int(np.ceil(len(ordered) * fraction))
    common_start = int(np.ceil(len(ordered) * 0.5))
    return ordered.iloc[:count], ordered.iloc[count:], ordered.iloc[common_start:]


def project_weights(values, lower, upper):
    """Euclidean projection onto a bounded simplex; sum of weights is one."""
    unconstrained = values + (1 - values.sum()) / len(values)
    if (unconstrained >= lower).all() and (unconstrained <= upper).all():
        return unconstrained
    level = brentq(
        lambda offset: np.clip(values - offset, lower, upper).sum() - 1,
        float(np.min(values - upper)),
        float(np.max(values - lower)),
        xtol=1e-14,
    )
    return np.clip(values - level, lower, upper)


def fast_tree_weights(predictions, truth):
    """Same convex objective/bounds as the earlier SLSQP weighting experiment.

    Centering tree outputs removes the common prediction under the sum-to-one
    constraint. Projected gradients avoid repeatedly factoring a 250-variable
    constrained system for a calibration set containing only 1–6 real answers.
    No objective, penalty or bounds are tuned on test labels.
    """
    matrix, truth = np.asarray(predictions, float), np.asarray(truth, float)
    if (
        matrix.ndim != 2
        or min(matrix.shape) == 0
        or truth.shape != (len(matrix),)
        or not np.isfinite(matrix).all()
        or not np.isfinite(truth).all()
    ):
        raise ValueError("Invalid personal tree-calibration measurements.")
    count = matrix.shape[1]
    equal = np.full(count, 1 / count)
    center = matrix.mean(axis=1)
    design = matrix - center[:, None]
    residual = center - truth
    lipschitz = 2 * (count + np.linalg.norm(design, ord=2) ** 2 / len(matrix))
    weights = equal.copy()
    lower, upper = 0.5 / count, 2 / count
    for _ in range(2000):
        delta = weights - equal
        error = design @ delta + residual
        gradient = 2 * design.T @ error / len(matrix) + 2 * count * delta
        updated = project_weights(weights - gradient / lipschitz, lower, upper)
        if np.max(np.abs(updated - weights)) < 1e-12:
            if not np.isclose(updated.sum(), 1, atol=1e-10):
                raise ValueError("Tree-weight normalization failed.")
            return updated
        weights = updated
    raise ValueError("Personal tree-weight solver did not converge.")


def personal_predictions(calibration, test, columns):
    """Fit only this runner's prefix. A single answer permits only a level."""
    x, xt, y = calibration[columns], test[columns], calibration.rpe_6_20
    constant = np.full(len(test), y.mean())
    result = {
        "personal/mean": constant,
        "personal/last_answer": np.full(len(test), y.iloc[-1]),
    }
    names = [*algorithms(), "svr", "gaussian_process", "linear_speed_trend"]
    if len(calibration) < 2 or y.nunique() < 2:
        # Explicit constant-level fallback is learned from ACTUAL personal
        # answers, never a fabricated label. No method can learn a slope here.
        result.update({"personal/" + name: constant for name in names})
        return result, "single_answer_or_constant_training_target"
    weights = np.full(len(calibration), 1 / len(calibration))
    for name in algorithms():
        model = fit_estimator(estimator(name), x, y, weights)
        result["personal/" + name] = model.predict(xt)
    scaler = SessionScaler().fit(x, sample_weight=weights)
    z, zt = scaler.transform(x), scaler.transform(xt)
    result["personal/svr"] = (
        SVR(C=4, epsilon=0.2).fit(z, y, sample_weight=weights).predict(zt)
    )
    result["personal/gaussian_process"] = (
        GaussianProcessRegressor(
            kernel=RationalQuadratic(length_scale=1, alpha=1),
            alpha=0.5,
            optimizer=None,
            normalize_y=True,
            random_state=42,
        )
        .fit(z, y)
        .predict(zt)
    )
    result["personal/linear_speed_trend"] = personal_speed_trend(calibration, test)
    return result, None


def run(frame, checkpoint):
    rows = {fraction: [] for fraction in FRACTIONS}
    folds = []
    for number, participant in enumerate(sorted(frame.participant.unique()), 1):
        target = frame.loc[frame.participant == participant].sort_values("speed_kmh")
        donors = frame.loc[frame.participant != participant]
        assert participant not in set(donors.participant)
        donor_weights = (
            1 / donors.groupby("participant").participant.transform("size").to_numpy()
        )
        # Shared bases are fixed for this runner and reused at every fraction.
        # Every reported shared prediction receives personal calibration.
        bases = {
            name: fit_estimator(
                estimator(name), donors[INPUTS], donors.rpe_6_20, donor_weights
            )
            for name in algorithms()
        }
        for fraction in FRACTIONS:
            calibration, test, common = prefix_split(target, fraction)
            predictions, fallback = personal_predictions(calibration, test, INPUTS)
            for name, model in bases.items():
                residual = calibration.rpe_6_20.to_numpy() - model.predict(
                    calibration[INPUTS]
                )
                base = model.predict(test[INPUTS])
                predictions["shared_personal_correction/" + name] = base + correction(
                    calibration, test, INPUTS, residual
                )
                if name != "random_forest":
                    continue
                cal_trees = tree_outputs(model, calibration[INPUTS])
                test_trees = tree_outputs(model, test[INPUTS])
                weights = fast_tree_weights(cal_trees, calibration.rpe_6_20)
                weighted = test_trees @ weights
                predictions["shared_personal_tree_weights/random_forest"] = weighted
                predictions[
                    "shared_tree_weights_plus_personal_correction/random_forest"
                ] = weighted + correction(
                    calibration,
                    test,
                    INPUTS,
                    calibration.rpe_6_20.to_numpy() - cal_trees @ weights,
                )
            for method, prediction in predictions.items():
                save_predictions(rows[fraction], method, test, prediction)
            folds.append(
                {
                    "participant": participant,
                    "requested_fraction": fraction,
                    "total_ratings": len(target),
                    "calibration_ratings": len(calibration),
                    "actual_fraction": len(calibration) / len(target),
                    "calibration_speeds_kmh": calibration.speed_kmh.tolist(),
                    "test_speeds_kmh": test.speed_kmh.tolist(),
                    "common_test_speeds_kmh": common.speed_kmh.tolist(),
                    "personal_model_fallback": fallback,
                }
            )
        if number % 10 == 0:
            print(
                f"{number}/{frame.participant.nunique()} runners: all five percentages complete",
                flush=True,
            )
            checkpoint.write_text(
                json.dumps(
                    {"completed_runners": number, "predictions": rows, "folds": folds},
                    allow_nan=False,
                )
            )
    results = []
    for fraction in FRACTIONS:
        own_folds = [fold for fold in folds if fold["requested_fraction"] == fraction]
        common_keys = {
            (fold["participant"], speed)
            for fold in own_folds
            for speed in fold["common_test_speeds_kmh"]
        }
        common_rows = [
            row
            for row in rows[fraction]
            if (row["participant"], row["speed_kmh"]) in common_keys
        ]
        results.append(
            {
                "requested_training_percent": int(round(fraction * 100)),
                "mean_actual_training_percent": float(
                    np.mean([f["actual_fraction"] for f in own_folds]) * 100
                ),
                "calibration_answers_min": min(
                    f["calibration_ratings"] for f in own_folds
                ),
                "calibration_answers_max": max(
                    f["calibration_ratings"] for f in own_folds
                ),
                "calibration_answers_mean": float(
                    np.mean([f["calibration_ratings"] for f in own_folds])
                ),
                "constant_personal_model_fallback_runners": sum(
                    f["personal_model_fallback"] is not None for f in own_folds
                ),
                "full_remainder": regression_summary(rows[fraction]),
                "common_final_half": regression_summary(common_rows),
            }
        )
    return results, folds, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame = bath_records(DATA / "bath-data.zip")
    checkpoint = args.output.with_suffix(".checkpoint.json")
    results, folds, predictions = run(frame, checkpoint)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "real_data_only": True,
        "source": "https://researchdata.bath.ac.uk/1550/",
        "source_sha256": hashlib.sha256(
            (DATA / "bath-data.zip").read_bytes()
        ).hexdigest(),
        "participants": frame.participant.nunique(),
        "ratings": len(frame),
        "target": "Recorded Borg RPE 6–20; not current fatigue 0–10",
        "feature_names": INPUTS,
        "split": "Earliest ceil(N*fraction) ratings train/calibrate; all later ratings test, frozen parameters. No random shuffle or test-label updates.",
        "common_test": "The same final N-ceil(N*0.5) ratings for every percentage and method.",
        "aggregation": "equal weight per runner; do not count repeated stages as independent people",
        "settings": {
            "base_regressors": "Current project estimator factory; fixed settings, seed42.",
            "personal_training_weight": "Each runner's calibration set has total weight one.",
            "correction": "Standardized personal features and penalized offset, Ridge alpha4.",
            "tree_weights": "Same objective/bounds as previous experiment: weights sum1, 0.5/N..2/N, penalty N*sum((w-1/N)^2); numerical solver verified against SLSQP.",
            "fallback": "One answer or constant targets: explicitly use observed personal mean for personal-only algorithms; no relationship can be learned.",
        },
        "limitations": [
            "Only 3–12 ratings per runner: fractions are coarse and rounded upward, not percentages of elapsed time.",
            "Within one speed-incremental test, not independent later-day sessions; higher speed is confounded with accumulated exercise.",
            "Source provides stage summaries, not overlapping raw windows; no missing distance/sprint/IMU was invented.",
            "Every runner is personally calibrated. Shared-base methods additionally use donor runners; personal-only methods do not.",
            "Donor collection timestamps are unavailable; shared-base results are retrospective cohort experiments, not causal deployment replays.",
            "These are exploratory repeated uses of the same dataset; no fresh independent confirmation or model promotion.",
            "No settings are selected by this script using test scores. Report every fraction and candidate, including poor scores.",
        ],
        "results": results,
        "folds": folds,
        "predictions": predictions,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    checkpoint.unlink(missing_ok=True)
    print(f"Saved: {args.output}", flush=True)
    for result in results:
        print(
            "TRAIN",
            result["requested_training_percent"],
            "BEST COMMON",
            result["common_final_half"][0],
            flush=True,
        )


if __name__ == "__main__":
    main()
