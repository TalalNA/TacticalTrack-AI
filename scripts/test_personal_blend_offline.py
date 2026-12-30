"""Offline chronological replay of the production 50/50 personal estimator.

Uses cached real SoccerMon session-exertion answers, not live sensors. Writes
research scores/predictions only; never edits player stores or saves models.
This is not a validation of current-fatigue prediction or a fresh test period.
"""

import argparse
import hashlib
import importlib.metadata as metadata
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from fatigue_dataset import read_package, score_frame

from tacticaltrack.fatigue_models import RandomForestSVRBlend

ROOT = Path(__file__).resolve().parents[1]
TRACK = "soccermon_session_rpe"


def replay_person(person, features):
    ordered = person.sort_values(["session_order_start", "report_order", "sample_id"])
    history = ordered.loc[ordered.split.eq("train")].copy()
    test = ordered.loc[ordered.split.eq("test")]
    if history.empty or test.empty:
        raise ValueError("Need earlier training and later test sessions per person")
    output = []
    for _, answer in test.groupby("session_id", sort=False):
        cutoff = answer.session_order_start.min()
        if not (
            history.session_order_end.max() < cutoff
            and history.report_order.max() < cutoff
        ):
            raise ValueError("A training answer or session reaches the forecast cutoff")
        model = RandomForestSVRBlend().fit(
            history[features],
            history.target_native,
            sample_weight=history.session_weight,
        )
        # Only measured inputs enter inference; the answer is unavailable here.
        forest, svr = model.components(answer[features])
        blend = model.predict(answer[features])
        np.testing.assert_allclose(blend, 0.5 * forest + 0.5 * svr, atol=1e-12)
        for name, predictions in [
            ("rf_depth2_leaf8", forest),
            ("linear_svr", svr),
            ("blend_50_50", blend),
        ]:
            for sample_id, value in zip(answer.sample_id, predictions, strict=True):
                output.append(
                    {
                        "method": name,
                        "sample_id": sample_id,
                        "prediction_native": float(value),
                        "training_rows": len(history),
                        "training_latest_end": history.session_order_end.max(),
                        "forecast_cutoff": cutoff,
                    }
                )
        # Reveal the saved genuine answer only after all three forecasts.
        history = pd.concat([history, answer], ignore_index=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data/benchmarks/fatigue-suite-v2"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/offline-blend-test"
    )
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    data, schema = read_package(args.dataset)
    spec = schema["tracks"][TRACK]
    data = data.loc[data.track_id.eq(TRACK) & data.benchmark_eligible].copy()
    if data.empty:
        raise ValueError("No cached eligible football sessions in this package")
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            pool.submit(replay_person, person, spec["feature_profiles"]["motion"]): name
            for name, person in data.groupby("participant_id")
        }
        for job in as_completed(jobs):
            records.extend(job.result())
            print(f"Completed offline replay: {jobs[job]}", flush=True)
    frame = pd.DataFrame(records)
    expected = set(data.loc[data.split.eq("test"), "sample_id"])
    source = data.set_index("sample_id", drop=False)
    scores = {}
    for method, predictions in frame.groupby("method"):
        if (
            predictions.sample_id.duplicated().any()
            or set(predictions.sample_id) != expected
        ):
            raise ValueError("Missing or duplicated test-session forecasts")
        scores[method] = score_frame(
            source.loc[predictions.sample_id],
            predictions.prediction_native.to_numpy(),
            spec,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output / "predictions.csv", index=False)
    (args.output / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    provenance = {
        "purpose": "offline software/performance replay; no live sensor connection",
        "target": spec["native_scale_name"],
        "current_fatigue_accuracy_validated": False,
        "new_independent_validation": False,
        "people": data.participant_id.nunique(),
        "recorded_sessions": data.session_id.nunique(),
        "initial_training_rows": int(data.split.eq("train").sum()),
        "later_test_rows": len(expected),
        "model_recipe": RandomForestSVRBlend().recipe(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "data_sha256": hashlib.sha256(
            (args.dataset / "observations.csv").read_bytes()
        ).hexdigest(),
        "versions": {
            name: metadata.version(name)
            for name in ["numpy", "pandas", "scikit-learn", "scipy"]
        },
        "player_store_modified": False,
        "model_artifacts_saved": False,
    }
    (args.output / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    lines = [
        "# Offline production-blend test",
        "",
        "Recorded whole-session exertion; five real players. Predict each later session, reveal its saved genuine answer, then retrain. No wearable, API server, player-store changes or saved serving models are involved.",
        "",
        "| Method | MAE /10 | RMSE /10 | Within one point |",
        "|---|---:|---:|---:|",
    ]
    for name, score in scores.items():
        lines.append(
            f"| {name} | {score['mae_scale_points_0_10']:.6f} | "
            f"{score['rmse_scale_points_0_10']:.6f} | "
            f"{score['within_one_scale_point_fraction']:.1%} |"
        )
    lines += [
        "",
        "These are reused retrospective exertion outcomes. Repeating this replay checks reproducibility; it creates no fresh independent validation. It does not establish accuracy for current in-session fatigue. That requires genuine paired fatigue answers and matching measurements, which may also be previously recorded rather than collected live.",
    ]
    (args.output / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\nOffline results — MAE in 0–10 session-exertion points:")
    for name, score in scores.items():
        print(f"  {name}: {score['mae_scale_points_0_10']:.6f}")
    print(f"Full report: {args.output / 'REPORT.md'}")
    print("Research replay only; current-fatigue accuracy remains unvalidated.")


if __name__ == "__main__":
    main()
