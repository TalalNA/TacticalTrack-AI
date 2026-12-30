"""Exploratory historical comparisons; never save or promote a serving model.

Read SQLite through consistent temporary backups. Demo answers remain demo
answers. Reusing recorded sessions is not a fresh prospective accuracy test.
Tree-weight settings are fixed before evaluation, not selected on these tests.
"""

import argparse
import json
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic
from sklearn.svm import SVR

from tacticaltrack.ai_store import AIStore
from tacticaltrack.fatigue_models import (
    SessionScaler,
    algorithms,
    feature_columns,
    fit_candidate,
    known_before,
    metrics,
    session_weights,
)
from tacticaltrack.hardware import ALL_HARDWARE_FEATURES
from tacticaltrack.numerics import bounded_report_predictions, validate_feature_values


def tree_weights(predictions, truth, weights):
    """Conservative personal combination of a frozen forest's tree outputs.

    The forest must not have trained on these calibration answers. Nonnegative
    weights sum to one and stay between half and twice their equal weight.
    The fixed penalty discourages fitting noise; no test labels set its value.
    This is an experimental setting, not an implementation of the JMLR paper.
    """
    matrix = np.asarray(predictions, float)
    truth, weights = np.asarray(truth, float), np.asarray(weights, float)
    if (
        matrix.ndim != 2
        or min(matrix.shape) == 0
        or truth.shape != (len(matrix),)
        or weights.shape != truth.shape
        or not np.isfinite(matrix).all()
        or not np.isfinite(truth).all()
        or not np.isfinite(weights).all()
        or (weights <= 0).any()
    ):
        raise ValueError("Invalid tree calibration inputs.")
    count = matrix.shape[1]
    equal = np.full(count, 1 / count)
    weights = weights / weights.sum()

    def objective(w):
        error = matrix @ w - truth
        delta = w - equal
        return (
            np.dot(weights, error**2) + count * np.dot(delta, delta),
            2 * matrix.T @ (weights * error) + 2 * count * delta,
        )

    result = minimize(
        objective,
        equal,
        jac=True,
        method="SLSQP",
        bounds=[(0.5 / count, 2 / count)] * count,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"maxiter": 500, "ftol": 1e-9},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"Tree-weight fitting failed: {result.message}")
    if (
        not np.isclose(result.x.sum(), 1, atol=1e-7)
        or ((result.x < 0.5 / count - 1e-7) | (result.x > 2 / count + 1e-7)).any()
    ):
        raise ValueError("Tree weights violated their constraints.")
    return result.x


def tree_outputs(forest, frame):
    # Individual sklearn trees were fitted internally without DataFrame names.
    return np.column_stack(
        [tree.predict(frame.to_numpy(float)) for tree in forest.estimators_]
    )


def snapshot(path):
    """Never instantiate the writable AIStore against the original database."""
    with tempfile.TemporaryDirectory(prefix="tacticaltrack-history-") as directory:
        copied = Path(directory) / "snapshot.sqlite3"
        with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as source:
            with sqlite3.connect(copied) as destination:
                source.backup(destination)
        store = AIStore(f"sqlite:///{copied}", data_origin="demonstration")
        try:
            records, fingerprint = store.training_snapshot()
        finally:
            store.close()
    return pd.DataFrame(records), fingerprint


def record(results, name, test, prediction, details):
    prediction = np.asarray(prediction, float)
    if prediction.shape != (len(test),) or not np.isfinite(prediction).all():
        raise ValueError("Invalid benchmark predictions.")
    prediction = np.clip(prediction, 0, 10)
    rows = results.setdefault(name, [])
    for position, (_, row) in enumerate(test.iterrows()):
        rows.append(
            {
                "player_id": str(row.player_id),
                "session_id": str(row.session_id),
                "reported": float(row.fatigue_0_10),
                "predicted": float(prediction[position]),
                **details,
            }
        )


def summarize(results):
    summaries = []
    for name, rows in results.items():
        frame = pd.DataFrame(rows)
        per_player = {
            str(player): metrics(group.reported, group.predicted, group)
            for player, group in frame.groupby("player_id")
        }
        summaries.append(
            {
                "method": name,
                **metrics(frame.reported, frame.predicted, frame),
                "per_player": per_player,
                "predictions": rows,
            }
        )
    # Scores with different session coverage must not be ranked against others.
    return sorted(summaries, key=lambda row: row["method"])


def matched_summary(results):
    """Compare all evaluated methods only on their common player/session keys."""
    if not results:
        return []
    common = set.intersection(
        *[
            {(r["player_id"], r["session_id"]) for r in rows}
            for rows in results.values()
        ]
    )
    if not common:
        return []
    return summarize(
        {
            name: [r for r in rows if (r["player_id"], r["session_id"]) in common]
            for name, rows in results.items()
        }
    )


def benchmark_demo(frame):
    results, unavailable = {}, []
    for player, local in frame.groupby("player_id"):
        sessions = (
            local.assign(_time=pd.to_datetime(local.session_started_at, utc=True))
            .groupby("session_id")
            ._time.min()
            .sort_values()
            .index.tolist()
        )
        # Latest up to three sessions; every fold has >=3 earlier sessions.
        for session in sessions[max(3, len(sessions) - 3) :]:
            test = local.loc[local.session_id == session]
            cutoff = test.session_started_at.min()
            training = known_before(local.loc[local.session_id != session], cutoff)
            donors = known_before(frame.loc[frame.player_id != player], cutoff)
            if training.session_id.nunique() < 3 or len(training) < 5:
                continue
            columns = feature_columns(training)
            details = {
                "cutoff_utc": cutoff,
                "training_sessions": training.session_id.drop_duplicates().tolist(),
                "training_rows": len(training),
                "feature_names": columns,
            }
            mean = np.average(training.fatigue_0_10, weights=session_weights(training))
            record(
                results, "player_mean_baseline", test, np.full(len(test), mean), details
            )
            for algorithm in algorithms():
                model = fit_candidate(
                    (algorithm, False, False), training, columns, donors, None
                )
                record(
                    results,
                    algorithm + "/personal",
                    test,
                    bounded_report_predictions(model, test[columns]),
                    details,
                )
            shared_ok = (
                len(donors) >= 20
                and donors.groupby(["player_id", "session_id"]).ngroups >= 3
            )
            if not shared_ok:
                unavailable.append(
                    {
                        "player_id": str(player),
                        "session_id": session,
                        "methods": "all_shared_and_tree_weight_methods",
                        "reason": "Insufficient earlier donor data at this cutoff.",
                    }
                )
                continue
            for algorithm in algorithms():
                model = fit_candidate(
                    (algorithm, True, False), training, columns, donors, None
                )
                extra = {
                    **details,
                    "donor_sessions": donors[["player_id", "session_id"]]
                    .drop_duplicates()
                    .values.tolist(),
                }
                record(
                    results,
                    algorithm + "/shared_personal_correction",
                    test,
                    bounded_report_predictions(model, test[columns]),
                    extra,
                )
                if algorithm != "random_forest":
                    continue
                base_columns = model.base_columns_
                calibration = tree_outputs(model.base_, training[base_columns])
                test_trees = tree_outputs(model.base_, test[base_columns])
                w = tree_weights(
                    calibration, training.fatigue_0_10, session_weights(training)
                )
                base, _ = model.components(test[columns])
                record(results, "random_forest/shared_equal_weights", test, base, extra)
                record(
                    results,
                    "random_forest/shared_personal_tree_weights",
                    test,
                    test_trees @ w,
                    {**extra, "personal_tree_weights": w.tolist()},
                )
                # Refit the small correction against the WEIGHTED base, so
                # the hybrid does not apply an adjustment for the wrong base.
                z = model.scaler_.transform(training[model.correction_columns_])
                model.correction_.fit(
                    np.column_stack([np.ones(len(z)), z]),
                    training.fatigue_0_10.to_numpy() - calibration @ w,
                    sample_weight=session_weights(training),
                )
                _, correction = model.components(test[columns])
                record(
                    results,
                    "random_forest/shared_tree_weights_plus_correction",
                    test,
                    test_trees @ w + correction,
                    {
                        **extra,
                        "note": "Personal correction fitted to weighted-base residuals on earlier sessions only.",
                    },
                )
    return {
        "results": summarize(results),
        "matched_results": matched_summary(results),
        "unavailable_folds": unavailable,
    }


def benchmark_public(path):
    frame = pd.read_csv(path)
    frame["fatigue_0_10"] = (
        frame.session_rpe_0_10
    )  # metrics interface only; target below is exertion.
    dates = pd.to_datetime(frame.session_id, errors="raise")
    results = {}
    # Compare on complete dates; never split a date between training and test.
    for date in sorted(dates.unique()):
        training, test = frame.loc[dates < date], frame.loc[dates == date]
        if len(training) < 15:
            continue
        columns = [
            c
            for c in ALL_HARDWARE_FEATURES
            if c in training and training[c].notna().all()
        ]
        x, xt = training[columns].astype(float), test[columns].astype(float)
        validate_feature_values(x)
        validate_feature_values(xt)
        weights = session_weights(training)
        details = {
            "training_sessions": training[["player_id", "session_id"]].values.tolist(),
            "feature_names": columns,
            "training_rows": len(training),
        }
        mean = np.average(training.fatigue_0_10, weights=weights)
        record(
            results, "training_mean_baseline", test, np.full(len(test), mean), details
        )
        for algorithm in algorithms():
            model = fit_candidate(
                (algorithm, False, False), training, columns, frame.iloc[:0], None
            )
            record(
                results, algorithm, test, bounded_report_predictions(model, xt), details
            )
        scaler = SessionScaler().fit(x, sample_weight=weights)
        z, zt = scaler.transform(x), scaler.transform(xt)
        models = {
            "svr_fixed_rbf": SVR(C=4, epsilon=0.2),
            "gaussian_process_fixed_rational_quadratic": GaussianProcessRegressor(
                kernel=RationalQuadratic(length_scale=1, alpha=1),
                alpha=0.5,
                optimizer=None,
                normalize_y=True,
                random_state=42,
            ),
        }
        for name, model in models.items():
            # Public rows are one per player/session, so all weights equal one.
            assert np.all(weights == 1)
            model.fit(z, training.fatigue_0_10)
            # Centered model inputs can be negative. Validate raw magnitudes
            # above, then let record reject nonfinite predictions before clipping.
            record(results, name, test, model.predict(zt), details)
    return {
        "target": "whole_session_exertion_0_10_not_current_fatigue",
        "results": summarize(results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    measured = {}
    for name in ["data/ai-training.sqlite3", "data/integration/training.sqlite3"]:
        with sqlite3.connect(
            f"file:{(root / name).resolve()}?mode=ro", uri=True
        ) as source:
            measured[name] = {
                "sessions": source.execute(
                    "SELECT count(*) FROM ai_sessions"
                ).fetchone()[0],
                "labeled_windows": source.execute(
                    "SELECT count(*) FROM ai_windows WHERE reported_fatigue IS NOT NULL"
                ).fetchone()[0],
            }
    frame, fingerprint = snapshot(root / "data/demonstration/ai-demo.sqlite3")
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "exploratory_fixed_settings_demo_latest_three_sessions_public_all_later_dates_after_fifteen_rows",
        "limitations": [
            "This command compares demonstration fatigue and public exertion only; see measured inventory separately.",
            "Demonstration answers are hypothetical, not genuine athlete observations.",
            "Historical sessions may have informed earlier development; this is not a new independent test.",
            "No candidate selected or promoted; later fresh sessions remain necessary.",
            "Compare methods only on identical evaluated sessions; shared methods may lack historical donors.",
            "Public exertion sessions do not establish instantaneous-fatigue or personalization accuracy.",
            "Fixed experimental settings are not exhaustive or nested hyperparameter optimization.",
            "Public session-date ordering cannot verify exact historical label-arrival times.",
        ],
        "measured_inventory": measured,
        "demo_snapshot_hash": fingerprint,
        "demo_completed_training_rows": len(frame),
        "demo_completed_training_sessions": frame.groupby(
            ["player_id", "session_id"]
        ).ngroups,
        "demonstration": benchmark_demo(frame),
        "public": benchmark_public(root / "data/public/soccermon/session-features.csv"),
        "not_tested": {
            "GAM": "Not installed; no dependencies installed for this benchmark.",
            "TabPFN": "Not installed; requires model weights/runtime and license review.",
            "online_adaptive_forest": "Not installed; no measured labeled stream to evaluate adaptation.",
            "deep_sequence_models": "No installed deep-learning runtime or suitable measured labeled sequences.",
            "unconstrained_tree_weights": "Excluded as an unnecessary high-variance challenger on hypothetical labels.",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for dataset in ["demonstration", "public"]:
        print(dataset.upper(), flush=True)
        for row in report[dataset]["results"]:
            print(
                f"{row['method']}: MAE={row['mae_0_10']:.4f}; sessions={row['session_count']}; rows={row['window_count']}",
                flush=True,
            )
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
