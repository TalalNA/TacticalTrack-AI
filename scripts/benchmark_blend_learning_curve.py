"""Replay fixed later sessions while varying earlier personal history.

Cached SoccerMon exertion only; not fresh current-fatigue validation. No player
stores or serving artifacts are changed. Each saved answer is revealed after
its forecast; discarded older history stays excluded throughout that replay.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from fatigue_dataset import read_package, score_frame

from tacticaltrack.fatigue_models import RandomForestSVRBlend

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = [5, 10, 20, 40, 60, 80, "all"]
TRACK = "soccermon_session_rpe"


def replay(person, features, budget):
    ordered = person.sort_values(["session_order_start", "report_order", "sample_id"])
    initial = ordered.loc[ordered.split.eq("train")]
    test = ordered.loc[ordered.split.eq("test")]
    session_ids = initial.session_id.drop_duplicates().tolist()
    keep = session_ids if budget == "all" else session_ids[-budget:]
    if budget != "all" and len(keep) != budget:
        raise ValueError("Not enough initial sessions for this budget")
    history = initial.loc[initial.session_id.isin(keep)].copy()
    provenance = {
        "participant_id": str(person.participant_id.iloc[0]),
        "budget": str(budget),
        "initial_session_ids": keep,
        "excluded_initial_session_ids": [sid for sid in session_ids if sid not in keep],
    }
    records = []
    for index, (_, answer) in enumerate(test.groupby("session_id", sort=False), 1):
        cutoff = answer.session_order_start.min()
        if not (
            history.session_order_end.max() < cutoff
            and history.report_order.max() < cutoff
        ):
            raise ValueError("Training crosses the prediction cutoff")
        model = RandomForestSVRBlend().fit(
            history[features],
            history.target_native,
            sample_weight=history.session_weight,
        )
        prediction = model.predict(answer[features])
        for sample_id, value in zip(answer.sample_id, prediction, strict=True):
            records.append(
                {
                    "budget": str(budget),
                    "sample_id": sample_id,
                    "prediction_native": float(value),
                    "test_session_number": index,
                    "training_sessions": history.session_id.nunique(),
                    "training_latest_end": history.session_order_end.max(),
                    "forecast_cutoff": cutoff,
                }
            )
        history = pd.concat([history, answer], ignore_index=True)
    return records, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data/benchmarks/fatigue-suite-v2"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/blend-learning-curve"
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    data, schema = read_package(args.dataset)
    spec = schema["tracks"][TRACK]
    data = data.loc[data.track_id.eq(TRACK) & data.benchmark_eligible].copy()
    source = data.set_index("sample_id", drop=False)
    expected = set(data.loc[data.split.eq("test"), "sample_id"])
    if not expected:
        raise ValueError("No eligible later test sessions")
    records, histories = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(replay, person, spec["feature_profiles"]["motion"], budget)
            for budget in BUDGETS
            for _, person in data.groupby("participant_id")
        ]
        for index, job in enumerate(as_completed(jobs), 1):
            rows, provenance = job.result()
            records.extend(rows)
            histories.append(provenance)
            print(f"Completed {index}/{len(jobs)} player/history replays", flush=True)
    predictions = pd.DataFrame(records)
    scores, rows = {}, []
    for budget in BUDGETS:
        part = predictions.loc[predictions.budget.eq(str(budget))]
        if part.sample_id.duplicated().any() or set(part.sample_id) != expected:
            raise ValueError("Budgets must forecast exactly the same test samples")
        scores[str(budget)] = {}
        for scope, subset in [
            ("all_later_sessions", part),
            ("first_five_per_player", part.loc[part.test_session_number.le(5)]),
        ]:
            score = score_frame(
                source.loc[subset.sample_id], subset.prediction_native.to_numpy(), spec
            )
            scores[str(budget)][scope] = score
            rows.append(
                {
                    "budget": str(budget),
                    "scope": scope,
                    "test_reports": len(subset),
                    **{
                        key: score[key]
                        for key in [
                            "mae_scale_points_0_10",
                            "rmse_scale_points_0_10",
                            "within_one_scale_point_fraction",
                        ]
                    },
                }
            )
    # The unlimited-history control must reproduce the previously saved replay.
    prior_path = ROOT / "reports/offline-blend-test/predictions.csv"
    parity = None
    if prior_path.exists():
        prior = pd.read_csv(prior_path)
        prior = prior.loc[prior.method.eq("blend_50_50")].set_index("sample_id")
        control = predictions.loc[predictions.budget.eq("all")].set_index("sample_id")
        if set(prior.index) != set(control.index):
            raise ValueError(
                "Control sample IDs differ from the saved production replay"
            )
        delta = np.abs(
            control.prediction_native - prior.loc[control.index].prediction_native
        )
        parity = float(delta.max())
        if parity > 1e-12:
            raise ValueError(
                "Unlimited-history control differs from the production replay"
            )
    args.output.mkdir(parents=True, exist_ok=True)
    predictions.sort_values(["budget", "sample_id"]).to_csv(
        args.output / "predictions.csv", index=False
    )
    pd.DataFrame(rows).to_csv(args.output / "learning_curve.csv", index=False)
    (args.output / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    (args.output / "histories.json").write_text(json.dumps(histories, indent=2) + "\n")
    provenance = {
        "target": spec["native_scale_name"],
        "people": int(data.participant_id.nunique()),
        "test_sessions_per_budget": len(expected),
        "budgets": BUDGETS,
        "history_selection": "most recent N original training sessions, then expanding on genuine later answers",
        "common_test_sessions": True,
        "hyperparameters_retuned": False,
        "original_control_max_prediction_difference": parity,
        "current_fatigue_validated": False,
        "new_independent_validation": False,
        "training_answer_availability": "source date ordering; within-day answer timing not verified",
        "player_stores_modified": False,
        "serving_models_saved": False,
        "recipe": RandomForestSVRBlend().recipe(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "data_sha256": hashlib.sha256(
            (args.dataset / "observations.csv").read_bytes()
        ).hexdigest(),
    }
    (args.output / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    lines = [
        "# Personal-history learning curve",
        "",
        "Five real players; the same 136 later whole-session exertion reports for every budget. Start with the most recent N earlier sessions; predict, reveal the genuine answer, and refit. Older discarded sessions never re-enter. Fixed production 50/50 recipe.",
        "",
        "| Earlier sessions at startup | MAE, all later sessions /10 | MAE, first five per player /10 |",
        "|---|---:|---:|",
    ]
    for budget in BUDGETS:
        score = scores[str(budget)]
        lines.append(
            f"| {budget} | {score['all_later_sessions']['mae_scale_points_0_10']:.6f} | {score['first_five_per_player']['mae_scale_points_0_10']:.6f} |"
        )
    lines += [
        "",
        "This is a reused retrospective session-exertion experiment, not validation of current in-session fatigue. Five players remain five independent people. Per-player metrics, high-report underestimation, bias and RMSE are in scores.json. Differences can reflect both the amount and recency of retained history. Low budgets stress the estimator and do not bypass application calibration gates. No serving model or player records were changed.",
    ]
    (args.output / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
