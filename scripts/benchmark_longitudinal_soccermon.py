"""Frozen per-player 10–50% calibration across independent real sessions.

Personal-only models see only that player's earlier sessions. Shared starting
models additionally see other players' sessions dated before the first test
session, never the target player's records. Every scored player is calibrated.
No RPE-derived load or held-out answers enter predictors or model selection.
"""

import argparse
import hashlib
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_historical_sessions import tree_outputs
from benchmark_personal_percentages import FRACTIONS, fast_tree_weights
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic
from sklearn.linear_model import Ridge
from sklearn.svm import SVR

from tacticaltrack.fatigue_models import (
    SessionScaler,
    algorithms,
    estimator,
    fit_estimator,
)
from tacticaltrack.hardware import MOTION_FEATURES
from tacticaltrack.numerics import validate_feature_values

ROOT = Path(__file__).resolve().parents[1]
INPUTS = [
    *MOTION_FEATURES,
    "session_high_speed_time_s",
    "observed_duration_s",
    "observed_coverage_ratio",
]
CORRECTION = [
    "mean_speed_mps",
    "mean_positive_acceleration_mps2",
    "mean_deceleration_mps2",
    "distance_from_speed_m",
    "session_high_speed_time_s",
]


def split_sessions(local, fraction):
    ordered = local.sort_values("session_date")
    if ordered.session_date.duplicated().any() or len(ordered) < 10:
        raise ValueError("Need at least ten unique-date labeled sessions per player.")
    k = int(np.ceil(len(ordered) * fraction))
    return (
        ordered.iloc[:k],
        ordered.iloc[k:],
        ordered.iloc[int(np.ceil(len(ordered) * 0.5)) :],
    )


def adjust(calibration, test, residual):
    scaler = SessionScaler().fit(calibration[CORRECTION])
    z, zt = (
        scaler.transform(calibration[CORRECTION]),
        scaler.transform(test[CORRECTION]),
    )
    # Each row is an independent session here, unlike the previous single-run
    # experiment. All sessions have weight one; do not collapse N sessions to
    # the effective weight of one run when applying the fixed Ridge penalty.
    model = Ridge(alpha=4, fit_intercept=False).fit(np.c_[np.ones(len(z)), z], residual)
    return model.predict(np.c_[np.ones(len(zt)), zt])


def add(rows, name, test, predictions):
    values = np.asarray(predictions, float)
    if values.shape != (len(test),) or not np.isfinite(values).all():
        raise ValueError("Invalid exertion predictions before clipping.")
    for row, prediction in zip(test.itertuples(index=False), np.clip(values, 0, 10)):
        rows.append(
            {
                "method": name,
                "player_id": row.player_id,
                "session_date": row.session_date,
                "reported": float(row.session_rpe_0_10),
                "predicted": float(prediction),
            }
        )


def summarize(rows):
    frame = pd.DataFrame(rows)
    scores = []
    for name, group in frame.groupby("method"):
        error = group.predicted - group.reported
        evaluated = group.assign(
            absolute=abs(error), squared=error**2, within=abs(error) <= 1, bias=error
        )
        players = evaluated.groupby("player_id")
        high = evaluated[evaluated.reported > 6]
        high_miss = high.assign(miss=high.bias < -1).groupby("player_id").miss.mean()
        scores.append(
            {
                "method": name,
                "mae_0_10": float(players.absolute.mean().mean()),
                "rmse_0_10": float(np.sqrt(players.squared.mean().mean())),
                "within_one_point_fraction": float(players.within.mean().mean()),
                "bias_0_10": float(players.bias.mean().mean()),
                "high_exertion_underestimated_over_one_fraction": float(
                    high_miss.mean()
                )
                if len(high)
                else None,
                "players": group.player_id.nunique(),
                "sessions": len(group),
                "per_player_mae": players.absolute.mean().to_dict(),
            }
        )
    return sorted(scores, key=lambda r: r["mae_0_10"])


def initial_donors(frame, player):
    """Freeze shared history before the earliest 10% test cutoff for fairness."""
    _, first_test, _ = split_sessions(frame.loc[frame.player_id == player], 0.1)
    cutoff = first_test.session_date.min()
    return frame.loc[
        (frame.player_id != player) & (frame.session_date < cutoff)
    ], cutoff


def run(frame):
    results, folds, predictions = [], [], {}
    shared = {}
    for player in sorted(frame.player_id.unique()):
        donors, boundary = initial_donors(frame, player)
        if len(donors) < 20:
            raise ValueError(
                "Insufficient earlier donor sessions for a frozen shared starting model."
            )
        validate_feature_values(donors[INPUTS])
        bases = {
            name: fit_estimator(
                estimator(name),
                donors[INPUTS],
                donors.session_rpe_0_10,
                np.ones(len(donors)),
            )
            for name in algorithms()
        }
        shared[player] = donors, boundary, bases
    for fraction in FRACTIONS:
        rows = []
        for player, local in frame.groupby("player_id"):
            calibration, test, common = split_sessions(local, fraction)
            cutoff = test.session_date.min()
            donors, donor_boundary, bases = shared[player]
            validate_feature_values(calibration[INPUTS])
            validate_feature_values(test[INPUTS])
            x, xt, y = calibration[INPUTS], test[INPUTS], calibration.session_rpe_0_10
            # Every model uses only available earlier independent sessions.
            add(rows, "personal/mean", test, np.full(len(test), y.mean()))
            add(rows, "personal/last_report", test, np.full(len(test), y.iloc[-1]))
            for name in algorithms():
                model = fit_estimator(estimator(name), x, y, np.ones(len(calibration)))
                add(rows, "personal/" + name, test, model.predict(xt))
            scaler = SessionScaler().fit(x)
            z, zt = scaler.transform(x), scaler.transform(xt)
            add(rows, "personal/svr", test, SVR(C=4, epsilon=0.2).fit(z, y).predict(zt))
            add(
                rows,
                "personal/gaussian_process",
                test,
                GaussianProcessRegressor(
                    kernel=RationalQuadratic(length_scale=1, alpha=1),
                    alpha=0.5,
                    optimizer=None,
                    normalize_y=True,
                    random_state=42,
                )
                .fit(z, y)
                .predict(zt),
            )
            if len(donors) < 20:
                raise ValueError(
                    "Insufficient earlier donor data for matched shared-model comparisons."
                )
            validate_feature_values(donors[INPUTS])
            assert (
                player not in set(donors.player_id)
                and donors.session_date.max() < cutoff
            )
            for name, base in bases.items():
                personal_residual = y.to_numpy() - base.predict(x)
                add(
                    rows,
                    "shared_personal_correction/" + name,
                    test,
                    base.predict(xt) + adjust(calibration, test, personal_residual),
                )
                if name != "random_forest":
                    continue
                cal_trees, test_trees = tree_outputs(base, x), tree_outputs(base, xt)
                weights = fast_tree_weights(cal_trees, y)
                weighted = test_trees @ weights
                add(rows, "shared_personal_tree_weights/random_forest", test, weighted)
                add(
                    rows,
                    "shared_tree_weights_plus_personal_correction/random_forest",
                    test,
                    weighted
                    + adjust(calibration, test, y.to_numpy() - cal_trees @ weights),
                )
            folds.append(
                {
                    "fraction": fraction,
                    "player_id": player,
                    "train_sessions": len(calibration),
                    "test_sessions": len(test),
                    "actual_training_fraction": len(calibration) / len(local),
                    "training_dates": calibration.session_date.tolist(),
                    "test_dates": test.session_date.tolist(),
                    "common_test_dates": common.session_date.tolist(),
                    "donor_sessions": len(donors),
                    "donor_latest_session_date": donors.session_date.max(),
                    "frozen_donor_cutoff_date": donor_boundary,
                    "cutoff_date": cutoff,
                }
            )
            print(
                f"{int(fraction * 100)}% player {player}: {len(calibration)} train / {len(test)} later test / {len(donors)} earlier donor sessions",
                flush=True,
            )
        common_keys = {
            (f["player_id"], d)
            for f in folds
            if f["fraction"] == fraction
            for d in f["common_test_dates"]
        }
        common_rows = [
            r for r in rows if (r["player_id"], r["session_date"]) in common_keys
        ]
        results.append(
            {
                "training_percent": int(round(fraction * 100)),
                "full_remainder": summarize(rows),
                "common_final_half": summarize(common_rows),
            }
        )
        predictions[str(fraction)] = rows
    return results, folds, predictions


def write_markdown(report, path):
    methods = sorted({s["method"] for s in report["results"][0]["full_remainder"]})
    lines = [
        "# Longitudinal personal calibration — SoccerMon",
        "",
        "Real GPS measurements and actual whole-session exertion reports only. Every scored player has personal calibration. Models are frozen at each cutoff; no later answers update them. No serving model or measured-player database is changed.",
        "",
        "Source: [SoccerMon](https://doi.org/10.5281/zenodo.10033832), CC BY 4.0. Target: **whole-session exertion RPE 0–10**, not live current fatigue.",
        "",
        "## Accepted data and calibration counts",
        "",
        "| Player ID | Accepted sessions |",
        "| --- | ---: |",
    ]
    lines += [
        f"| {player} | {count} |"
        for player, count in report["accepted_sessions_per_player"].items()
    ]
    lines += [
        "",
        "| Share | Total personal training sessions | Later test sessions |",
        "| --- | ---: | ---: |",
    ]
    for result in report["results"]:
        folds = [
            f
            for f in report["folds"]
            if round(f["fraction"] * 100) == result["training_percent"]
        ]
        lines.append(
            f"| {result['training_percent']}% | {sum(f['train_sessions'] for f in folds)} | {sum(f['test_sessions'] for f in folds)} |"
        )
    for scope, title in [
        ("full_remainder", "Predict every remaining later session"),
        (
            "common_final_half",
            "Predict the identical final sessions at every training share",
        ),
    ]:
        lines += [
            "",
            "## " + title,
            "",
            "Average absolute error, lower is better; units are RPE points on 0–10. Metrics first average per player, then give players equal influence.",
            "",
            "| Method | 10% | 20% | 30% | 40% | 50% |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        matrix = [{s["method"]: s for s in r[scope]} for r in report["results"]]
        for method in methods:
            lines.append(
                "| "
                + method
                + " | "
                + " | ".join(f"{m[method]['mae_0_10']:.3f}" for m in matrix)
                + " |"
            )
    lines += [
        "",
        "## Interpretation and limits",
        "",
        "- Players were selected by available indexed record count, not model scores. Failed sensor/report checks are listed in the extraction manifest. No labels were duplicated across sensor windows.",
        "- Inputs are measured motion features, including covered distance and observed high-speed duration. Missing raw IMU, body profiles and physiology are not invented. No RPE-derived sRPE/load is a predictor.",
        "- Private models use only that player’s earlier sessions. Shared bases use only other players’ sessions dated strictly before the test cutoff; they then receive the target player’s own calibration. No uncalibrated-player score is reported.",
        "- Each player's shared starting model is frozen before their earliest 10% test cutoff and reused at every percentage. Thus extra donor data do not confound the personal calibration learning curve.",
        "- Report submission timestamps are unavailable. Earlier-session label availability is assumed from dates; this is a retrospective experiment, not a prospective deployment trial.",
        "- Each accepted row is one independent session. Fits give sessions equal weight; metrics additionally give each player equal influence. Every percentage uses the same accepted cohort. Common-tail tables score identical sessions across percentages.",
        "- Models and scalers are refitted on training data only, with fixed settings; no test-score tuning or promotion. Ridge and personal-correction alpha=4; RF/CatBoost/XGBoost use the project factory. The weight experiment uses its previous conservative constraints.",
        "- Only five selected players are available before quality filtering; hundreds of sessions do not create hundreds of independent players. These are exploratory results, not calibrated accuracy for live fatigue.",
        "",
        f"[Full predictions, per-player metrics, split dates and provenance]({path.name}).",
        "",
    ]
    path.with_suffix(".md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = ROOT / "data/public/soccermon-longitudinal/session-features.csv"
    frame = pd.read_csv(source).sort_values(["player_id", "session_date"])
    if frame.duplicated(["player_id", "session_date"]).any():
        raise ValueError("Duplicate session labels.")
    if not frame.session_rpe_0_10.between(0, 10).all():
        raise ValueError("Real finite 0–10 session exertion reports are required.")
    results, folds, predictions = run(frame)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "real_data_only": True,
        "target": "Reported whole-session exertion 0–10; not instantaneous fatigue.",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "feature_names": INPUTS,
        "runtime_versions": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "scipy", "scikit-learn"]
        },
        "benchmark_source_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "accepted_sessions_per_player": frame.groupby("player_id").size().to_dict(),
        "results": results,
        "folds": folds,
        "predictions": predictions,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_markdown(report, args.output)
    print("SAVED", args.output, flush=True)


if __name__ == "__main__":
    main()
