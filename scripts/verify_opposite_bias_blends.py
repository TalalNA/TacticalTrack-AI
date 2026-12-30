"""Independently rescore opposite-bias decisions, arithmetic and controls."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fatigue_dataset import read_package
from report_blend_sensitivity import independent_metrics

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text())


def check(value, expected):
    if not np.isclose(value, expected, atol=1e-12, rtol=0):
        raise ValueError(f"Independent mismatch: {value} versus {expected}")


def error_stats(error, w):
    return {
        "bias": float(np.sum(w * error) / np.sum(w)),
        "mae": float(np.sum(w * np.abs(error)) / np.sum(w)),
        "mse": float(np.sum(w * error**2) / np.sum(w)),
        "over_fraction": float(np.sum(w * (error > 0)) / np.sum(w)),
        "under_fraction": float(np.sum(w * (error < 0)) / np.sum(w)),
    }


def verify(output):
    provenance = load(output / "provenance.json")
    for path, expected in provenance["sha256"].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed evaluated source/result: {path}")
    original = Path(provenance["source_run"])
    data, _ = read_package(ROOT / "data/benchmarks/fatigue-suite-v2")
    data = data.loc[
        data.track_id.eq("soccermon_session_rpe") & data.benchmark_eligible
    ].copy()
    for column in ("session_order_start", "session_order_end", "report_order"):
        data[column] = pd.to_datetime(data[column], utc=True)
    source = data.set_index("sample_id", drop=False)
    cutoff = pd.Timestamp(provenance["common_selection_cutoff"])
    selection = load(output / "selection.json")
    tunings = {
        t["participant"]: t
        for t in (load(p) for p in (original / "tuning-checkpoints").glob("*.json"))
    }
    if set(tunings) != set(data.participant_id) or set(selection["personal"]) != set(
        tunings
    ):
        raise ValueError("Missing participant selection")
    earlier_checks = 0
    scopes = {"global": selection["global"], **selection["personal"]}
    for scope, saved in scopes.items():
        people = list(tunings) if scope == "global" else [scope]
        all_errors, all_weights = {}, []
        for person in people:
            tuning = tunings[person]
            q = source.loc[tuning["validation_ids"]]
            if not (
                q.participant_id.eq(person).all()
                and q.split.eq("train").all()
                and q.session_order_end.max() < cutoff
                and q.report_order.max() < cutoff
            ):
                raise ValueError("Selection uses future/other-player labels")
            for fold in tuning["folds"]:
                t, v = (
                    source.loc[fold["training_ids"]],
                    source.loc[fold["validation_ids"]],
                )
                if not (
                    t.session_order_end.max() < v.session_order_start.min()
                    and t.report_order.max() < v.session_order_start.min()
                    and set(t.session_id).isdisjoint(v.session_id)
                ):
                    raise ValueError("Earlier fold history is not causal")
            w = 1 / q.groupby("session_id").sample_id.transform("size").to_numpy(float)
            all_weights.append(w / w.sum() / len(people))
            for trial in tuning["trials"]:
                key = json.dumps([trial["family"], trial["parameters"]], sort_keys=True)
                all_errors.setdefault(key, []).append(
                    np.asarray(trial["prediction"]) - q.target_native.to_numpy(float)
                )
        w = np.concatenate(all_weights)
        errors = {key: np.concatenate(values) for key, values in all_errors.items()}
        stats = {key: error_stats(values, w) for key, values in errors.items()}
        for key, values in stats.items():
            for metric, value in values.items():
                check(value, saved["component_stats"][key][metric])
                earlier_checks += 1
        above = {
            key
            for key, s in stats.items()
            if s["bias"] > 0 and s["over_fraction"] > 0.5
        }
        below = {
            key
            for key, s in stats.items()
            if s["bias"] < 0 and s["under_fraction"] > 0.5
        }
        expected_pairs = {
            (a, b) for a in above for b in below if json.loads(a)[0] != json.loads(b)[0]
        }
        if len(expected_pairs) != saved["qualifying_pairs"] or len(
            saved["trials"]
        ) != 6 * len(expected_pairs):
            raise ValueError("Opposite-bias candidate coverage differs")
        for trial in saved["trials"]:
            a, b, fraction = trial["over"], trial["under"], trial["weight_over"]
            if (a, b) not in expected_pairs:
                raise ValueError(
                    "Selected components are not earlier opposite-bias models"
                )
            if trial["method"] == "cancel_earlier_bias":
                check(
                    fraction, -stats[b]["bias"] / (stats[a]["bias"] - stats[b]["bias"])
                )
            elif trial["method"] != "grid" or fraction not in (
                0.1,
                0.25,
                0.5,
                0.75,
                0.9,
            ):
                raise ValueError("Unexpected blend-weight policy")
            for metric, value in error_stats(
                fraction * errors[a] + (1 - fraction) * errors[b], w
            ).items():
                check(value, trial[metric])
                earlier_checks += 1
        for label, choice in saved["choices"].items():
            if not expected_pairs:
                if choice is not None:
                    raise ValueError("A missing opposite pair was fabricated")
                continue
            eligible = [
                t
                for t in saved["trials"]
                if (
                    t["method"] == "cancel_earlier_bias"
                    if label == "cancel_bias"
                    else t["method"] == "grid"
                    and (label != "equal" or t["weight_over"] == 0.5)
                )
            ]
            expected = min(
                eligible,
                key=lambda t: (
                    t["mae"],
                    t["mse"],
                    t["over"],
                    t["under"],
                    t["weight_over"],
                ),
            )
            if choice != expected:
                raise ValueError("Choice is not the minimum-error earlier candidate")
    refs = (
        pd.read_csv(original / "predictions.csv")
        .set_index(["policy", "sample_id"])
        .prediction_native
    )
    history_checks, arithmetic_checks, controls = 0, 0, []
    checkpoints = [load(p) for p in (output / "replay-checkpoints").glob("*.json")]
    for result in checkpoints:
        person = result["participant"]
        own = data.loc[data.participant_id.eq(person)].sort_values(
            ["session_order_start", "report_order", "sample_id"]
        )
        history = own.loc[own.split.eq("train")].sample_id.tolist()
        sessions = list(own.loc[own.split.eq("test")].groupby("session_id", sort=False))
        if len(sessions) != len(result["audit"]):
            raise ValueError("Missing replay histories")
        for audit, (_, q) in zip(result["audit"], sessions, strict=True):
            t = source.loc[history]
            if not (
                audit["training_ids"] == history
                and audit["forecast_ids"] == q.sample_id.tolist()
                and t.session_order_end.max() < q.session_order_start.min()
                and t.report_order.max() < q.session_order_start.min()
            ):
                raise ValueError("Replay history differs from the causal prefix")
            history.extend(q.sample_id.tolist())
            history_checks += 1
        parts = {
            (r["sample_id"], r["component_key"]): r["prediction"]
            for r in result["component_forecasts"]
        }
        for row in result["forecasts"]:
            name, sid = row["policy"], row["sample_id"]
            base = float(refs.loc["current_rf_svr", sid])
            if name in {"current_rf_svr", "prior_selected_triple"}:
                expected = float(
                    refs.loc[
                        "global_best_triple"
                        if name == "prior_selected_triple"
                        else name,
                        sid,
                    ]
                )
            else:
                scope, label = name.split("_", 1)
                selected = (
                    selection["global"]
                    if scope == "global"
                    else selection["personal"][person]
                )
                choice = selected["choices"][label]
                if bool(row["fallback_no_qualifying_pair"]) != (choice is None):
                    raise ValueError("Unavailable pair is not explicitly flagged")
                expected = (
                    (
                        choice["weight_over"] * parts[sid, choice["over"]]
                        + (1 - choice["weight_over"]) * parts[sid, choice["under"]]
                    )
                    if choice
                    else base
                )
            check(row["prediction_native"], expected)
            arithmetic_checks += 1
        plan = selection["personal"][person]["choices"]["tuned_mae"]
        for sid in own.loc[own.split.eq("test"), "sample_id"]:
            base = float(refs.loc["current_rf_svr", sid])
            a, b = (
                (parts[sid, plan["over"]], parts[sid, plan["under"]])
                if plan
                else (base, base)
            )
            for name, prediction in (
                ("selected_over_only", a),
                ("selected_under_only", b),
                ("same_selected_pair_50_50", (a + b) / 2),
            ):
                controls.append(
                    {"policy": name, "sample_id": sid, "prediction_native": prediction}
                )
    scores, forecasts = (
        load(output / "scores.json"),
        pd.read_csv(output / "predictions.csv"),
    )
    expected = set(data.loc[data.split.eq("test"), "sample_id"])
    later_checks = 0
    for policy, score in scores.items():
        part = forecasts.loc[forecasts.policy.eq(policy)]
        if part.sample_id.duplicated().any() or set(part.sample_id) != expected:
            raise ValueError("Later coverage is not identical")
        for metric, value in independent_metrics(
            source.loc[part.sample_id], part.prediction_native.to_numpy()
        ).items():
            if value is None:
                if score[metric] is not None:
                    raise ValueError("Unexpected metric availability")
            else:
                check(value, score[metric])
            later_checks += 1
    control_frame = pd.DataFrame(controls).sort_values(["policy", "sample_id"])
    control_scores = {
        name: independent_metrics(
            source.loc[part.sample_id], part.prediction_native.to_numpy()
        )
        for name, part in control_frame.groupby("policy")
    }
    control_frame.to_csv(output / "ablation-predictions.csv", index=False)
    (output / "ablation-scores.json").write_text(
        json.dumps(control_scores, indent=2) + "\n"
    )
    return (
        {
            "independently_recomputed_earlier_metrics": earlier_checks,
            "independently_checked_forecast_values": arithmetic_checks,
            "audited_expanding_histories": history_checks,
            "independently_recomputed_later_metrics": later_checks,
            "all_input_checksums_match": True,
            "earlier_choices_verified": True,
        },
        scores,
        control_scores,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/opposite-bias-blends-2026-12-02"
    )
    args = parser.parse_args()
    audit, scores, controls = verify(args.output)
    (args.output / "independent-verification.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    lines = [
        "",
        "## Same selected components used alone",
        "",
        "Diagnostic ablations use the exact personal pairs selected earlier by MAE, with the same explicit fallback for unavailable players. They were added after the initial replay to distinguish blending from simply choosing a different main algorithm. No component is selected using later errors.",
        "",
        "| Control | Later MAE /10 | RMSE /10 | Bias |",
        "|---|---:|---:|---:|",
    ]
    for name, s in controls.items():
        lines.append(
            f"| {name} | {s['mae_scale_points_0_10']:.6f} | {s['rmse_scale_points_0_10']:.6f} | {s['bias_scale_points_0_10']:+.6f} |"
        )
    a, b = scores["current_rf_svr"], scores["personal_tuned_mae"]
    selection = load(args.output / "selection.json")
    original_people = {p["participant_id"]: p for p in a["per_person"]}
    blended_people = {p["participant_id"]: p for p in b["per_person"]}
    lines += [
        "",
        "## Personally selected pairs",
        "",
        "Above/below describes earlier validation, not a guarantee for the next recording.",
        "",
        "| Player suffix | Earlier-over model | Weight | Earlier-under model | Weight | Original MAE | Personal blend MAE |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    records = []
    for player, s in sorted(selection["personal"].items()):
        choice = s["choices"]["tuned_mae"]
        over = json.loads(choice["over"])[0] if choice else "No qualifying pair"
        under = json.loads(choice["under"])[0] if choice else "Retain RF/SVR"
        over_weight = choice["weight_over"] if choice else None
        under_weight = 1 - choice["weight_over"] if choice else None
        old_mae = original_people[player]["mae_scale_points_0_10"]
        new_mae = blended_people[player]["mae_scale_points_0_10"]
        ow = f"{over_weight:.0%}" if choice else "—"
        uw = f"{under_weight:.0%}" if choice else "—"
        lines.append(
            f"| {player[-8:]} | {over} | {ow} | {under} | {uw} | {old_mae:.6f} | {new_mae:.6f} |"
        )
        records.append(
            {
                "participant_id": player,
                "earlier_over_model": over,
                "over_weight": over_weight,
                "earlier_under_model": under,
                "under_weight": under_weight,
                "original_mae": old_mae,
                "personal_blend_mae": new_mae,
                "no_qualifying_pair": choice is None,
            }
        )
    pd.DataFrame(records).to_csv(args.output / "per-player-recipes.csv", index=False)
    lines += [
        "",
        f"The earlier-selected personal blend reduces aggregate MAE by {100 * (a['mae_scale_points_0_10'] - b['mae_scale_points_0_10']) / a['mae_scale_points_0_10']:.2f}% relative to RF/SVR. All three eligible players improve in this reused period; the other two retain the reference. However, high-report underestimation over one point increases from {a['high_report_underestimated_over_one_scale_point_fraction']:.1%} to {b['high_report_underestimated_over_one_scale_point_fraction']:.1%}. Lower average error does not remove that tradeoff, and no serving-policy change is made.",
        "",
        f"Independent audit checked {audit['independently_recomputed_earlier_metrics']} earlier metrics/choices, {audit['independently_checked_forecast_values']} later forecast values, {audit['audited_expanding_histories']} expanding histories and {audit['independently_recomputed_later_metrics']} later metrics.",
        "",
    ]
    report = args.output / "REPORT.md"
    original = report.read_text().split("\n## Same selected components used alone")[0]
    report.write_text(original + "\n".join(lines))
    print(json.dumps(audit, indent=2))
    print("Same-component controls:", json.dumps(controls))


if __name__ == "__main__":
    main()
