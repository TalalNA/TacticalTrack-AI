"""Replay score-preserving intervals for the two retained saved predictors.

Reads historical forecasts; never trains a predictor or writes a player store.
Higher-error experimental families are deliberately absent from this runner.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from fatigue_dataset import read_package, score_frame

from tacticaltrack.uncertainty import interval_from_scores

ROOT = Path(__file__).resolve().parents[1]
RETAINED = ("baseline_50_50", "personal_baseline_residual")


def replay(dataset, checkpoints, output):
    data, schema = read_package(dataset)
    data = data.loc[
        data.track_id.eq("soccermon_session_rpe") & data.benchmark_eligible
    ].copy()
    if data.duplicated(["participant_id", "session_id"]).any():
        raise ValueError("Expected one recorded report per player/session")
    for key in ("session_order_start", "session_order_end", "report_order"):
        data[key] = pd.to_datetime(data[key], utc=True, errors="raise")
    source = data.set_index("sample_id", drop=False)
    rows, identities = [], set()
    files = sorted(checkpoints.glob("*.json"))
    for path in files:
        saved = json.loads(path.read_text())
        player = saved["participant"]
        if player in identities:
            raise ValueError("Repeated player checkpoint")
        identities.add(player)
        person = data.loc[data.participant_id.eq(player)]
        initial = set(person.loc[person.split.eq("train"), "sample_id"])
        expected = set(person.loc[person.split.eq("test"), "sample_id"])
        for policy in RETAINED:
            earlier = pd.DataFrame(
                [r for r in saved["inner_predictions"] if r["policy"] == policy]
            )
            later = pd.DataFrame(
                [r for r in saved["predictions"] if r["policy"] == policy]
            )
            if (
                earlier.sample_id.duplicated().any()
                or not set(earlier.sample_id) <= initial
            ):
                raise ValueError("Invalid earlier calibration forecasts")
            if later.sample_id.duplicated().any() or set(later.sample_id) != expected:
                raise ValueError("Incomplete saved point forecasts")
            earlier = earlier.assign(
                _order=source.loc[earlier.sample_id, "session_order_start"].to_numpy()
            ).sort_values("_order")
            later = later.assign(
                _order=source.loc[later.sample_id, "session_order_start"].to_numpy()
            ).sort_values("_order")
            errors = [
                dict(
                    sample_id=r.sample_id,
                    score=abs(
                        float(source.loc[r.sample_id, "target_native"])
                        - r.prediction_native
                    ),
                )
                for r in earlier.itertuples()
            ]
            for forecast in later.itertuples():
                recent = errors[-50:]
                ids = [item["sample_id"] for item in recent]
                cutoff = source.loc[forecast.sample_id, "session_order_start"]
                if (
                    not source.loc[ids].participant_id.eq(player).all()
                    or source.loc[ids].session_order_end.max() >= cutoff
                    or source.loc[ids].report_order.max() >= cutoff
                ):
                    raise ValueError(
                        "Calibration includes an unavailable or foreign answer"
                    )
                state = interval_from_scores(
                    forecast.prediction_native, [item["score"] for item in errors]
                )
                # Independently check the finite-sample order statistic and endpoints.
                rank = math.ceil((len(recent) + 1) * 0.9)
                if state["available"]:
                    radius = sorted(item["score"] for item in recent)[rank - 1]
                    np.testing.assert_allclose(
                        [
                            state["radius_0_10"],
                            state["lower_0_10"],
                            state["upper_0_10"],
                        ],
                        [
                            radius,
                            max(0, forecast.prediction_native - radius),
                            min(10, forecast.prediction_native + radius),
                        ],
                        atol=1e-12,
                        rtol=0,
                    )
                rows.append(
                    dict(
                        policy=policy,
                        sample_id=forecast.sample_id,
                        participant_id=player,
                        prediction_native=float(forecast.prediction_native),
                        available=state["available"],
                        lower=state["lower_0_10"],
                        upper=state["upper_0_10"],
                        calibration_ids=ids,
                    )
                )
                errors.append(
                    dict(
                        sample_id=forecast.sample_id,
                        score=abs(
                            float(source.loc[forecast.sample_id, "target_native"])
                            - forecast.prediction_native
                        ),
                    )
                )
    if identities != set(data.participant_id):
        raise ValueError("Checkpoint cohort differs from recorded data")
    frame = pd.DataFrame(rows)
    metrics = {}
    for policy, group in frame.groupby("policy"):
        point = score_frame(
            source.loc[group.sample_id],
            group.prediction_native.to_numpy(),
            schema["tracks"]["soccermon_session_rpe"],
        )
        available = group.loc[group.available]
        per = []
        for player, f in available.groupby("participant_id"):
            y = source.loc[f.sample_id, "target_native"].to_numpy()
            per.append(
                dict(
                    participant_id=player,
                    coverage=float(
                        np.mean((f.lower.to_numpy() <= y) & (y <= f.upper.to_numpy()))
                    ),
                    mean_width=float(np.mean(f.upper - f.lower)),
                )
            )
        metrics[policy] = dict(
            mae=point["mae_scale_points_0_10"],
            observed_coverage=float(np.mean([p["coverage"] for p in per])),
            mean_width=float(np.mean([p["mean_width"] for p in per])),
            available_forecasts=len(available),
            point_predictions_unchanged=True,
            per_player=per,
        )
    output.mkdir(parents=True, exist_ok=True)
    (output / "intervals.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    provenance = dict(
        retained_predictors=RETAINED,
        point_models_retrained=False,
        serving_models_changed=False,
        new_independent_validation=False,
        coverage_guaranteed=False,
        input_hashes={
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [dataset / "observations.csv", *files]
        },
        independently_checked_intervals=int(frame.available.sum()),
    )
    (output / "verification.json").write_text(json.dumps(provenance, indent=2) + "\n")
    lines = [
        "# Retained predictors and score-preserving intervals",
        "",
        "Only the original blend and the lower-average-error residual candidate are retained from these experiments. This runner reads their previously saved predictions and adds rolling empirical ranges; it never trains or selects a predictor.",
        "",
        "| Predictor | Saved MAE | Observed coverage | Mean width |",
        "|---|---:|---:|---:|",
    ]
    for name, s in metrics.items():
        lines.append(
            f"| {name} | {s['mae']:.6f} | {s['observed_coverage']:.1%} | {s['mean_width']:.4f} |"
        )
    lines += [
        "",
        "Ranges use only this player's earlier genuine resolved forecasts, last 50 sessions, minimum 20, nominal coverage target 90%. Every retained point prediction is copied unchanged. Order statistics, bounds and availability cutoffs are independently checked. Coverage is player-balanced and retrospective; these reused session-exertion histories do not establish future coverage or current-fatigue accuracy. Historical reports retain rejected results as evidence, not supported predictors.",
    ]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data/benchmarks/fatigue-suite-v2"
    )
    parser.add_argument(
        "--checkpoints", type=Path, default=ROOT / "reports/history-models/checkpoints"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/retained-intervals"
    )
    args = parser.parse_args()
    replay(args.dataset, args.checkpoints, args.output)


if __name__ == "__main__":
    main()
