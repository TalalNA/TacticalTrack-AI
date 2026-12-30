"""Independent checks and report for intentionally high prediction blends."""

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


def close(value, expected):
    if not np.isclose(value, expected, atol=1e-12, rtol=0):
        raise ValueError(f"Independent mismatch: {value} versus {expected}")


def stats(error, w):
    return {
        "bias": float(np.average(error, weights=w)),
        "mae": float(np.average(abs(error), weights=w)),
        "mse": float(np.average(error**2, weights=w)),
        "over_fraction": float(np.average(error > 0, weights=w)),
        "under_fraction": float(np.average(error < 0, weights=w)),
    }


def verify(output):
    provenance = load(output / "provenance.json")
    for name, expected in provenance["sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Evaluated input changed: {name}")
    frame, _ = read_package(ROOT / "data/benchmarks/fatigue-suite-v2")
    frame = frame.loc[
        frame.track_id.eq("soccermon_session_rpe") & frame.benchmark_eligible
    ].copy()
    for column in ("session_order_start", "session_order_end", "report_order"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    source = frame.set_index("sample_id", drop=False)
    cutoff = pd.Timestamp(provenance["common_selection_cutoff"])
    tunings = sorted(
        [load(p) for p in (output / "tuning-checkpoints").glob("*.json")],
        key=lambda t: t["participant"],
    )
    selection, plans = (
        load(output / "selection.json"),
        load(output / "selected-recipes.json"),
    )
    if {t["participant"] for t in tunings} != set(frame.participant_id):
        raise ValueError("Incomplete tuning cohort")
    earlier_checks = 0
    for scope, saved in {
        "global": selection["global"],
        **selection["personal"],
    }.items():
        people = (
            tunings
            if scope == "global"
            else [t for t in tunings if t["participant"] == scope]
        )
        truths, weights, pieces = [], [], {}
        for tuning in people:
            query = source.loc[tuning["validation_ids"]]
            if not (
                query.split.eq("train").all()
                and query.participant_id.eq(tuning["participant"]).all()
                and query.session_order_end.max() < cutoff
                and query.report_order.max() < cutoff
            ):
                raise ValueError("Selection uses future or other-player answers")
            for fold in tuning["folds"]:
                t, q = (
                    source.loc[fold["training_ids"]],
                    source.loc[fold["validation_ids"]],
                )
                if not (
                    t.session_order_end.max() < q.session_order_start.min()
                    and t.report_order.max() < q.session_order_start.min()
                    and set(t.session_id).isdisjoint(q.session_id)
                ):
                    raise ValueError("Earlier component fitting is not chronological")
            truths.extend(query.target_native.to_numpy(float))
            w = 1 / query.groupby("session_id").sample_id.transform("size").to_numpy(
                float
            )
            weights.extend(w / w.sum() / len(people))
            for trial in tuning["trials"]:
                key = json.dumps([trial["family"], trial["parameters"]], sort_keys=True)
                pieces.setdefault(key, []).extend(trial["prediction"])
        truth, w = np.asarray(truths), np.asarray(weights)
        predictions = {key: np.asarray(values, float) for key, values in pieces.items()}
        raw_stats = {key: stats(p - truth, w) for key, p in predictions.items()}
        upper_cache = {}
        for trial in saved["trials"]:
            upper, lower = trial["upper"], trial["lower"]
            offset, weight = trial["offset"], trial["upper_weight"]
            if weight not in provenance["upper_weights"]:
                raise ValueError("Unexpected weight")
            if trial["kind"] == "shift":
                if (
                    offset not in provenance["offsets"]
                    or json.loads(upper)[0] == "upper_quantile_gb"
                ):
                    raise ValueError("Unexpected shifted component")
            elif trial["kind"] == "quantile":
                family, parameters = json.loads(upper)
                if (
                    family != "upper_quantile_gb"
                    or offset != 0
                    or parameters["alpha"] not in provenance["quantiles"]
                ):
                    raise ValueError("Unexpected upper-quantile component")
            else:
                raise ValueError("Unknown deliberate-overprediction method")
            if (upper, offset) not in upper_cache:
                p = np.minimum(10, np.maximum(0, predictions[upper] + offset))
                upper_cache[upper, offset] = (p, stats(p - truth, w))
            p, upper_stats = upper_cache[upper, offset]
            low_stats = raw_stats[lower]
            if trial["same_regular_predictor"] != (upper == lower):
                raise ValueError("Same-predictor control is mislabeled")
            if not (
                upper_stats["bias"] > 0
                and upper_stats["over_fraction"] > 0.5
                and low_stats["bias"] < 0
                and low_stats["under_fraction"] > 0.5
                and json.loads(lower)[0] != "upper_quantile_gb"
            ):
                raise ValueError("Earlier above/below qualification fails")
            for metric, value in stats(
                weight * p + (1 - weight) * predictions[lower] - truth, w
            ).items():
                close(value, trial[metric])
                earlier_checks += 1
        for name, choice in saved["choices"].items():
            eligible = [
                t
                for t in saved["trials"]
                if (
                    t["kind"] == "quantile"
                    if name == "quantile"
                    else t["kind"] == "shift"
                    and (name != "shift_same_predictor" or t["same_regular_predictor"])
                )
            ]
            expected = (
                min(
                    eligible,
                    key=lambda t: (
                        t["mae"],
                        t["mse"],
                        t["upper"],
                        t["lower"],
                        t["offset"],
                        t["upper_weight"],
                    ),
                )
                if eligible
                else None
            )
            if choice != expected:
                raise ValueError("A frozen choice is not the earlier MAE winner")
        rf = next(
            p for key, p in predictions.items() if json.loads(key)[0] == "random_forest"
        )
        svr = next(
            p for key, p in predictions.items() if json.loads(key)[0] == "linear_svr"
        )
        residual = truth - (rf + svr) / 2
        close(saved["baseline_mean_correction"], float(np.average(residual, weights=w)))
        order = np.argsort(residual)
        close(
            saved["baseline_median_correction"],
            residual[order[np.searchsorted(np.cumsum(w[order]), w.sum() / 2)]],
        )
    history_checks, arithmetic_checks = 0, 0
    original_refs = pd.read_csv(
        ROOT / "reports/opposite-bias-blends-2026-12-02/predictions.csv"
    )
    original_refs = original_refs.set_index(["policy", "sample_id"]).prediction_native
    controls = []
    for result in (load(p) for p in (output / "replay-checkpoints").glob("*.json")):
        player = result["participant"]
        own = frame.loc[frame.participant_id.eq(player)].sort_values(
            ["session_order_start", "report_order", "sample_id"]
        )
        history = own.loc[own.split.eq("train")].sample_id.tolist()
        sessions = list(own.loc[own.split.eq("test")].groupby("session_id", sort=False))
        if len(sessions) != len(result["audit"]):
            raise ValueError("Missing replay history")
        for audit, (_, query) in zip(result["audit"], sessions, strict=True):
            t = source.loc[history]
            if not (
                audit["training_ids"] == history
                and audit["forecast_ids"] == query.sample_id.tolist()
                and t.session_order_end.max() < query.session_order_start.min()
                and t.report_order.max() < query.session_order_start.min()
            ):
                raise ValueError("Replay used the wrong training prefix")
            history.extend(query.sample_id.tolist())
            history_checks += 1
        components = {
            (r["sample_id"], r["component_key"]): r["prediction"]
            for r in result["component_forecasts"]
        }
        for row in result["forecasts"]:
            policy, sid = row["policy"], row["sample_id"]
            current = float(original_refs.loc["current_rf_svr", sid])
            if policy in {
                "current_rf_svr",
                "prior_selected_triple",
                "prior_opposite_personal",
            }:
                expected = float(
                    original_refs.loc[
                        "personal_tuned_mae"
                        if policy == "prior_opposite_personal"
                        else policy,
                        sid,
                    ]
                )
            else:
                plan = plans[player][policy]
                if policy.endswith("_correction"):
                    label = (
                        "baseline_mean_correction"
                        if policy == "personal_mean_correction"
                        else "baseline_median_correction"
                    )
                    close(plan["correction"], selection["personal"][player][label])
                    expected = float(np.clip(current + plan["correction"], 0, 10))
                else:
                    scope, label = policy.split("_", 1)
                    selected = (
                        selection["global"]
                        if scope == "global"
                        else selection["personal"][player]
                    )
                    if plan != selected["choices"][label]:
                        raise ValueError("Replay plan differs from earlier selection")
                    if plan is None:
                        expected = current
                    else:
                        high = float(
                            np.clip(
                                components[sid, plan["upper"]] + plan["offset"], 0, 10
                            )
                        )
                        expected = (
                            plan["upper_weight"] * high
                            + (1 - plan["upper_weight"])
                            * components[sid, plan["lower"]]
                        )
            close(expected, row["prediction_native"])
            arithmetic_checks += 1
        for sid in own.loc[own.split.eq("test"), "sample_id"]:
            current = float(original_refs.loc["current_rf_svr", sid])
            for kind in ("shift", "quantile"):
                plan = plans[player][f"personal_{kind}"]
                raw_upper = components[sid, plan["upper"]] if plan else current
                lower = components[sid, plan["lower"]] if plan else current
                high = (
                    float(np.clip(raw_upper + plan["offset"], 0, 10))
                    if plan
                    else current
                )
                for label, value in (("upper_only", high), ("lower_only", lower)):
                    controls.append(
                        {
                            "policy": f"{kind}_{label}",
                            "sample_id": sid,
                            "prediction_native": value,
                        }
                    )
                if kind == "shift":
                    plain = (
                        plan["upper_weight"] * raw_upper
                        + (1 - plan["upper_weight"]) * lower
                        if plan
                        else current
                    )
                    controls.append(
                        {
                            "policy": "shift_pair_without_upward_shift",
                            "sample_id": sid,
                            "prediction_native": plain,
                        }
                    )
    scores, forecasts = (
        load(output / "scores.json"),
        pd.read_csv(output / "predictions.csv"),
    )
    expected_ids = set(frame.loc[frame.split.eq("test"), "sample_id"])
    later_checks = 0
    for policy, score in scores.items():
        part = forecasts.loc[forecasts.policy.eq(policy)]
        if part.sample_id.duplicated().any() or set(part.sample_id) != expected_ids:
            raise ValueError("Unequal later report coverage")
        for metric, value in independent_metrics(
            source.loc[part.sample_id], part.prediction_native.to_numpy()
        ).items():
            if value is not None:
                close(value, score[metric])
            elif score[metric] is not None:
                raise ValueError("Unexpected available metric")
            later_checks += 1
    control_frame = pd.DataFrame(controls)
    control_scores = {
        name: independent_metrics(
            source.loc[part.sample_id], part.prediction_native.to_numpy()
        )
        for name, part in control_frame.groupby("policy")
    }
    control_frame.to_csv(output / "component-control-predictions.csv", index=False)
    (output / "component-control-scores.json").write_text(
        json.dumps(control_scores, indent=2) + "\n"
    )
    return (
        {
            "earlier_metrics_recomputed": earlier_checks,
            "frozen_choices_verified": True,
            "forecast_values_checked": arithmetic_checks,
            "expanding_histories_checked": history_checks,
            "later_metrics_recomputed": later_checks,
            "all_source_checksums_match": True,
        },
        scores,
        plans,
    )


def report(output, scores, plans, audit):
    lines = [
        "# Deliberately high predictors paired with ordinary underpredictors",
        "",
        "Offline whole-session exertion, five recorded players and 136 reused later sessions. Genuine answers are unchanged. No serving artifact, measured store or live service is modified.",
        "",
        "Two methods create the high branch: add +0.25/+0.5/+1/+2 to a bounded ordinary prediction, or train Gradient Boosting with quantile loss at alpha 0.65/0.8/0.9 (150 trees, depth 2, leaf minimum 3, learning rate 0.04). Training-only session-weighted scaling and session weights match the ordinary models. Both the modified branch and its ordinary partner must empirically qualify as above/below predictors on earlier validation: mean error and majority direction agree. A quantile model is not assumed to be above merely from its name.",
        "",
        "All parameters, branch choices and blend weights use the original three chronological earlier folds, entirely before the common first outer test date. After selection, they are frozen while components refit only after each completed session's genuine answer. Missing qualifying pairs retain the current control explicitly. Shared and player-specific choices are separate policies.",
        "",
        "| Policy | Later MAE /10 | RMSE /10 | Bias | Within one point | High-report underestimate >1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, s in sorted(
        scores.items(), key=lambda item: item[1]["mae_scale_points_0_10"]
    ):
        high = s["high_report_underestimated_over_one_scale_point_fraction"]
        text = "unavailable" if high is None else f"{high:.1%}"
        lines.append(
            f"| {name} | {s['mae_scale_points_0_10']:.6f} | {s['rmse_scale_points_0_10']:.6f} | {s['bias_scale_points_0_10']:+.6f} | {s['within_one_scale_point_fraction']:.1%} | {text} |"
        )
    lines += ["", "## Selected shared recipes", ""]
    first = plans[sorted(plans)[0]]
    for name, plan in first.items():
        if not name.startswith("global_"):
            continue
        if plan is None:
            lines.append(f"- {name}: unavailable.")
        else:
            upper, lower = json.loads(plan["upper"]), json.loads(plan["lower"])
            lines.append(
                f"- {name}: {plan['upper_weight']:.0%} {upper[0]} `{upper[1]}` with +{plan['offset']:g} output shift, and {1 - plan['upper_weight']:.0%} {lower[0]} `{lower[1]}`. Earlier MAE {plan['mae']:.6f}; earlier combined bias {plan['bias']:+.6f}."
            )
    current = scores["current_rf_svr"]["mae_scale_points_0_10"]
    forced = {
        name: s
        for name, s in scores.items()
        if name
        not in {"current_rf_svr", "prior_selected_triple", "prior_opposite_personal"}
    }
    best = min(forced, key=lambda name: forced[name]["mae_scale_points_0_10"])
    lines += [
        "",
        "## Interpretation",
        "",
        f"The lowest MAE among the new forced-high/correction policies is {best}: {forced[best]['mae_scale_points_0_10']:.6f}, versus current RF/SVR {current:.6f}. None is promoted. The prior natural per-player opposite-bias result is {scores['prior_opposite_personal']['mae_scale_points_0_10']:.6f}, retained here solely as an unchanged control.",
        "",
        "Shifting a copy of a predictor and blending it with the same unshifted predictor adds no new measured information. Away from component clipping, w*(f+d)+(1-w)*f = f+w*d: this is a constant correction. Clipping can change the boundary behavior. Mean/median corrections of the current model are included to test that simpler explanation. Component-control scores additionally show the selected high and low branches used alone, and the exact shifted pair without its upward shift.",
        "",
        "Earlier over/under tendencies can reverse later. Forcing a high output is not evidence that it is closer to the genuine answer. A model with an upper-quantile loss changes the error objective; it does not guarantee a high output on every unseen session. Lower underestimation and lower average error are separate objectives.",
        "",
        "This period has already been explored repeatedly, with only five independent people. These are reused exertion outcomes, not fresh prospective validation or current-fatigue accuracy. Dates establish ordering; exact sensor/report availability is not independently verified. No labels, serving models or live services were changed.",
        "",
        f"Independent audit: {audit['earlier_metrics_recomputed']} earlier trial metrics and all frozen choices; {audit['forecast_values_checked']} forecast values; {audit['expanding_histories_checked']} expanding histories; {audit['later_metrics_recomputed']} later aggregate metrics. Source/data checksums match.",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/forced-upper-blends-2026-12-02"
    )
    args = parser.parse_args()
    audit, scores, plans = verify(args.output)
    report(args.output, scores, plans, audit)
    (args.output / "independent-verification.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    print(json.dumps(audit, indent=2))
    print(f"Report: {args.output / 'REPORT.md'}")


if __name__ == "__main__":
    main()
