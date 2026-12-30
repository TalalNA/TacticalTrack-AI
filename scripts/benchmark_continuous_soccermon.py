"""Predict-then-observe expanding-history adaptation on the accepted sessions.

Same source, features, models and fixed shared priors as the frozen experiment.
Retrain on all prior personal reports before the next prediction. Current and
future answers never enter fitting. This simulates immediate post-session
feedback, not a partial_fit forest or production model promotion.
"""

import argparse
import hashlib
import importlib.metadata
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_historical_sessions import tree_outputs
from benchmark_longitudinal_soccermon import (
    INPUTS,
    ROOT,
    adjust,
    initial_donors,
    split_sessions,
    summarize,
)
from benchmark_personal_percentages import FRACTIONS, fast_tree_weights
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic
from sklearn.svm import SVR

from tacticaltrack.fatigue_models import (
    SessionScaler,
    algorithms,
    estimator,
    fit_estimator,
)
from tacticaltrack.numerics import validate_feature_values


def predict_next(history, next_features, bases):
    """Only earlier labeled history and the next session's sensor inputs."""
    if list(next_features.columns) != INPUTS or len(next_features) != 1:
        raise ValueError("Exactly one unlabeled next-session feature row is required.")
    x, y = history[INPUTS], history.session_rpe_0_10
    validate_feature_values(x)
    validate_feature_values(next_features)
    predictions = {
        "personal/mean": float(y.mean()),
        "personal/last_report": float(y.iloc[-1]),
    }
    for name in algorithms():
        model = fit_estimator(estimator(name), x, y, np.ones(len(history)))
        predictions["personal/" + name] = float(model.predict(next_features)[0])
    scaler = SessionScaler().fit(x)
    z, zt = scaler.transform(x), scaler.transform(next_features)
    predictions["personal/svr"] = float(SVR(C=4, epsilon=0.2).fit(z, y).predict(zt)[0])
    predictions["personal/gaussian_process"] = float(
        GaussianProcessRegressor(
            kernel=RationalQuadratic(length_scale=1, alpha=1),
            alpha=0.5,
            optimizer=None,
            normalize_y=True,
            random_state=42,
        )
        .fit(z, y)
        .predict(zt)[0]
    )
    for name, base in bases.items():
        residual = y.to_numpy() - base.predict(x)
        delta = adjust(history, next_features, residual)
        predictions["shared_personal_correction/" + name] = float(
            base.predict(next_features)[0] + delta[0]
        )
        if name != "random_forest":
            continue
        cal_trees, next_trees = tree_outputs(base, x), tree_outputs(base, next_features)
        weights = fast_tree_weights(cal_trees, y)
        weighted = float((next_trees @ weights)[0])
        predictions["shared_personal_tree_weights/random_forest"] = weighted
        predictions["shared_tree_weights_plus_personal_correction/random_forest"] = (
            weighted
            + float(
                adjust(history, next_features, y.to_numpy() - cal_trees @ weights)[0]
            )
        )
    if not np.isfinite(list(predictions.values())).all():
        raise ValueError("Nonfinite adaptive predictions before clipping.")
    return {name: float(np.clip(value, 0, 10)) for name, value in predictions.items()}


def simulate_player(
    local, bases, predictor=predict_next, *, previous=None, checkpoint=None
):
    """One deterministic expanding pass covers every requested starting share.

    Refitting from scratch with a fixed seed depends on accumulated history,
    not the earlier starting fraction. Therefore a session's adaptive forecast
    is identical across starting shares once all its earlier answers are known.
    """
    ordered = local.sort_values("session_date").reset_index(drop=True)
    initial = int(np.ceil(len(ordered) * 0.1))
    previous = previous or []
    predictions = list(previous)
    dates = {row["session_date"] for row in previous}
    start = initial + len(dates)
    if dates != set(ordered.iloc[initial:start].session_date):
        raise ValueError(
            "Checkpoint is not a consecutive prefix of this player's test sessions."
        )
    history = ordered.iloc[:start].copy()
    for index in range(start, len(ordered)):
        next_input = ordered.iloc[[index]][INPUTS]
        # The predictor cannot access this or any future report: its arguments
        # contain only earlier labels and the next measured feature vector.
        forecast = predictor(history.copy(), next_input.copy(), bases)
        current = ordered.iloc[index]
        # Reveal and score the actual answer only AFTER the forecast exists.
        actual = float(current.session_rpe_0_10)
        for method, value in forecast.items():
            if not np.isfinite(value) or not 0 <= value <= 10:
                raise ValueError("Invalid pre-answer forecast.")
            # Calculate the current forecast's error BEFORE exposing this row
            # as training data. The genuine answer, not the prediction or its
            # error alone, then joins history for the next supervised refit.
            residual = actual - float(value)
            predictions.append(
                {
                    "method": method,
                    "player_id": current.player_id,
                    "session_date": current.session_date,
                    "reported": actual,
                    "predicted": float(value),
                    "residual_actual_minus_prediction": residual,
                    "absolute_error_0_10": abs(residual),
                    "squared_error": residual**2,
                    "training_sessions_before_prediction": len(history),
                    "available_training_sessions_after_feedback": len(history) + 1,
                    "latest_personal_training_date": history.session_date.max(),
                }
            )
        # The genuine observed answer becomes training data for NEXT session.
        history = pd.concat([history, ordered.iloc[[index]]], ignore_index=True)
        if checkpoint and ((index + 1) % 20 == 0 or index + 1 == len(ordered)):
            checkpoint(predictions)
        if (index + 1) % 20 == 0 or index + 1 == len(ordered):
            print(
                f"Player {current.player_id[-8:]}: {index + 1}/{len(ordered)} sessions observed after prediction",
                flush=True,
            )
    return predictions


def compare_rows(adaptive, frozen):
    """Paired comparisons require exactly identical player/session/method keys."""
    key = lambda row: (row["method"], row["player_id"], row["session_date"])
    first, second = {key(r): r for r in adaptive}, {key(r): r for r in frozen}
    if (
        len(first) != len(adaptive)
        or len(second) != len(frozen)
        or first.keys() != second.keys()
    ):
        raise ValueError("Adaptive/frozen prediction coverage differs.")
    if any(first[k]["reported"] != second[k]["reported"] for k in first):
        raise ValueError("Adaptive and frozen ground-truth reports differ.")
    adaptive_scores, frozen_scores = summarize(adaptive), summarize(frozen)
    old = {r["method"]: r for r in frozen_scores}
    paired = []
    for row in adaptive_scores:
        reference = old[row["method"]]
        changes = {
            player: row["per_player_mae"][player] - reference["per_player_mae"][player]
            for player in row["per_player_mae"]
        }
        paired.append(
            {
                "method": row["method"],
                "adaptive_mae": row["mae_0_10"],
                "frozen_mae": reference["mae_0_10"],
                "mae_change": row["mae_0_10"] - reference["mae_0_10"],
                "relative_error_reduction_percent": 100
                * (1 - row["mae_0_10"] / reference["mae_0_10"])
                if reference["mae_0_10"]
                else None,
                "improved_players": sum(v < -1e-12 for v in changes.values()),
                "worsened_players": sum(v > 1e-12 for v in changes.values()),
                "tied_players": sum(abs(v) <= 1e-12 for v in changes.values()),
                "per_player_mae_change": changes,
            }
        )
    return {"adaptive": adaptive_scores, "frozen": frozen_scores, "paired": paired}


def evaluate(frame, all_predictions, frozen):
    results, folds = [], []
    for fraction in FRACTIONS:
        remainder, common_rows = [], []
        for player, local in frame.groupby("player_id"):
            calibration, test, common = split_sessions(local, fraction)
            test_dates, common_dates = set(test.session_date), set(common.session_date)
            selected = [
                r
                for r in all_predictions
                if r["player_id"] == player and r["session_date"] in test_dates
            ]
            remainder.extend(selected)
            common_rows.extend(r for r in selected if r["session_date"] in common_dates)
            folds.append(
                {
                    "fraction": fraction,
                    "player_id": player,
                    "initial_training_sessions": len(calibration),
                    "test_sessions": len(test),
                    "initial_training_dates": calibration.session_date.tolist(),
                    "test_dates": test.session_date.tolist(),
                    "common_test_dates": common.session_date.tolist(),
                }
            )
        old = frozen["predictions"][str(fraction)]
        # Before the first newly observed answer at EACH starting share, the
        # adaptive refit must reproduce that share's frozen initial forecast.
        initial_dates = {
            f["player_id"]: min(f["test_dates"])
            for f in folds
            if f["fraction"] == fraction
        }
        frozen_first = {
            (r["method"], r["player_id"]): r["predicted"]
            for r in old
            if r["session_date"] == initial_dates[r["player_id"]]
        }
        for row in remainder:
            if row["session_date"] == initial_dates[
                row["player_id"]
            ] and not np.isclose(
                row["predicted"],
                frozen_first[row["method"], row["player_id"]],
                rtol=0,
                atol=1e-8,
            ):
                raise ValueError(
                    "Initial forecast differs from the frozen model before adaptation."
                )
        common_keys = {(r["player_id"], r["session_date"]) for r in common_rows}
        old_common = [
            r for r in old if (r["player_id"], r["session_date"]) in common_keys
        ]
        results.append(
            {
                "initial_training_percent": int(round(fraction * 100)),
                "full_remainder": compare_rows(remainder, old),
                "common_final_half": compare_rows(common_rows, old_common),
            }
        )
    return results, folds


def write_markdown(report, path):
    methods = sorted(
        row["method"] for row in report["results"][0]["full_remainder"]["adaptive"]
    )
    lines = [
        "# Continuous personal adaptation — same accepted SoccerMon sessions",
        "",
        "**Predict first, reveal the genuine report, then retrain for the next session.** No current or future answer is fitted before its forecast is recorded. Models are refit on expanding personal history; these are batch retraining simulations, not native incremental forests.",
        "",
        "Same 694 accepted sessions, five players, input columns, fixed hyperparameters and shared starting models as the frozen benchmark. Real whole-session exertion RPE 0–10; not instantaneous fatigue ground truth. No serving models or measured-player stores changed.",
        "",
        "## Continuous adaptation: all remaining later sessions",
        "",
        "Average absolute error, RPE points; lower is better. Each player has equal influence. Percentages describe initial personal calibration only.",
        "",
        "| Method | 10% start | 20% start | 30% start | 40% start | 50% start |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    matrix = [
        {r["method"]: r for r in s["full_remainder"]["adaptive"]}
        for s in report["results"]
    ]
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
        "## Adaptive versus frozen: identical final 346 sessions",
        "",
        "The adaptive common-tail score is identical at every starting percentage: by the same later session, expanding refits have accumulated precisely the same prior personal answers. This is expected, not a stuck prediction. Frozen models retain different calibration prefixes.",
        "",
        "| Method | Adaptive | Frozen 10% | Frozen 20% | Frozen 30% | Frozen 40% | Frozen 50% |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    old = [
        {r["method"]: r for r in s["common_final_half"]["frozen"]}
        for s in report["results"]
    ]
    adaptive = {
        r["method"]: r for r in report["results"][0]["common_final_half"]["adaptive"]
    }
    for method in methods:
        lines.append(
            "| "
            + method
            + f" | {adaptive[method]['mae_0_10']:.3f} | "
            + " | ".join(f"{m[method]['mae_0_10']:.3f}" for m in old)
            + " |"
        )
    lines += [
        "",
        "## Per-player errors on the common final sessions",
        "",
        "| Method | "
        + " | ".join(p[-8:] for p in sorted(report["accepted_sessions_per_player"]))
        + " |",
        "| --- | "
        + " | ".join("---:" for _ in report["accepted_sessions_per_player"])
        + " |",
    ]
    for method in methods:
        lines.append(
            "| "
            + method
            + " | "
            + " | ".join(
                f"{adaptive[method]['per_player_mae'][p]:.3f}"
                for p in sorted(report["accepted_sessions_per_player"])
            )
            + " |"
        )
    lines += [
        "",
        "## Protocol and limitations",
        "",
        "- Every player begins with genuine personal calibration. No uncalibrated-player inference is evaluated.",
        "- A model sees all earlier answers, predicts the next measured session, and only then receives that session’s actual exertion report. It never trains on its own predictions.",
        "- Feedback is assumed available after every session and before the next accepted date. The release does not provide exact report-submission timestamps. Sparse or delayed feedback would produce different results.",
        "- The same initial shared bases are frozen before each player’s earliest 10% test cutoff. Only personal histories, corrections and weights adapt; other players’ future records never update these bases.",
        "- Random Forest, boosting, Ridge, SVR and GP are refit from scratch on all accumulated history. Private tree weights and corrections are refit against the frozen base. No decay, forgetting, drift detector or hyperparameter tuning is introduced.",
        "- Deterministic full-history refitting permits one expanding pass from 10% to represent every later starting share exactly. This equivalence would not hold for path-dependent warm starts, stochastic online updates, rolling windows or different shared bases.",
        "- Same cohort and identical test keys are required for every adaptive-versus-frozen comparison. The common tail removes changing-test-period effects. Full-remainder scores span different dates at different initial shares.",
        "- Five players and repeated analysis of this same cohort do not establish general superiority or live-fatigue accuracy. Results are exploratory; no model is promoted.",
        "",
        f"[Full predictions, before-prediction training counts, per-player comparisons and source checksums]({path.name}).",
        "",
    ]
    path.with_suffix(".md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = ROOT / "data/public/soccermon-longitudinal/session-features.csv"
    old_path = ROOT / "reports/longitudinal-calibration-percentages-2026-11-18.json"
    frozen = json.loads(old_path.read_text())
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_hash != frozen["source_sha256"] or INPUTS != frozen["feature_names"]:
        raise ValueError(
            "Dataset or input contract differs from the frozen comparison."
        )
    for package, version in frozen["runtime_versions"].items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f"{package} version differs from frozen experiment.")
    frame = pd.read_csv(source).sort_values(["player_id", "session_date"])
    if (
        frame.duplicated(["player_id", "session_date"]).any()
        or not frame.session_rpe_0_10.between(0, 10).all()
    ):
        raise ValueError("Invalid session identities or real exertion answers.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.output.with_suffix(".checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def process(player):
        donors, boundary = initial_donors(frame, player)
        bases = {
            name: fit_estimator(
                estimator(name),
                donors[INPUTS],
                donors.session_rpe_0_10,
                np.ones(len(donors)),
            )
            for name in algorithms()
        }
        checkpoint_path = checkpoint_dir / (player + ".json")
        previous = []
        if checkpoint_path.exists():
            saved = json.loads(checkpoint_path.read_text())
            if (
                saved["source_sha256"] == source_hash
                and saved["code_sha256"] == code_hash
            ):
                previous = saved["predictions"]

        def save(rows):
            temporary = checkpoint_path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(
                    {
                        "source_sha256": source_hash,
                        "code_sha256": code_hash,
                        "predictions": rows,
                    },
                    allow_nan=False,
                )
            )
            temporary.replace(checkpoint_path)

        rows = simulate_player(
            frame.loc[frame.player_id == player],
            bases,
            previous=previous,
            checkpoint=save,
        )
        save(rows)
        return (
            player,
            rows,
            {
                "player_id": player,
                "cutoff_date": boundary,
                "donor_sessions": len(donors),
                "latest_donor_session_date": donors.session_date.max(),
            },
        )

    predictions, priors = [], []
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(process, player) for player in sorted(frame.player_id.unique())
        ]
        for job in as_completed(jobs):
            _, rows, prior = job.result()
            predictions.extend(rows)
            priors.append(prior)
    results, folds = evaluate(frame, predictions, frozen)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "real_data_only": True,
        "source_sha256": source_hash,
        "frozen_report_sha256": hashlib.sha256(old_path.read_bytes()).hexdigest(),
        "benchmark_source_sha256": code_hash,
        "feature_names": INPUTS,
        "target": "Whole-session reported exertion 0–10; not instantaneous current fatigue.",
        "adaptation": "Expanding-history batch refit after each genuine report; predict then observe; no decay.",
        "accepted_sessions_per_player": frame.groupby("player_id").size().to_dict(),
        "shared_priors": priors,
        "results": results,
        "folds": folds,
        "predictions": predictions,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_markdown(report, args.output)
    print("SAVED", args.output, flush=True)


if __name__ == "__main__":
    main()
