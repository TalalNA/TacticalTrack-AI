"""Independent arithmetic/selection audit for the internal SVR loss variant."""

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


def check(a, b):
    if not np.isclose(a, b, atol=1e-12, rtol=0):
        raise ValueError(f"Independent mismatch: {a} versus {b}")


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
            raise ValueError(f"Changed evaluated source/input: {name}")
    data, _ = read_package(ROOT / "data/benchmarks/fatigue-suite-v2")
    data = data.loc[
        data.track_id.eq("soccermon_session_rpe") & data.benchmark_eligible
    ].copy()
    for column in ("session_order_start", "session_order_end", "report_order"):
        data[column] = pd.to_datetime(data[column], utc=True)
    source = data.set_index("sample_id", drop=False)
    cutoff = pd.Timestamp(provenance["common_cutoff"])
    tuned = sorted(
        [load(p) for p in (output / "tuning-checkpoints").glob("*.json")],
        key=lambda t: t["participant"],
    )
    selection, plans = (
        load(output / "selection.json"),
        load(output / "selected-recipes.json"),
    )
    earlier_checks, optimizer_count, max_gradient, earlier_parity = 0, 0, 0.0, 0.0
    for t in tuned:
        for diagnostics in t["optimizer_diagnostics"]:
            for fit in diagnostics.values():
                if not fit["solver_success"] or not np.isfinite(fit["objective"]):
                    raise ValueError("An optimizer did not succeed")
                optimizer_count += 1
                max_gradient = max(max_gradient, fit["gradient_max_abs"])
        native = next(
            r["prediction"] for r in t["ordinary_trials"] if r["family"] == "linear_svr"
        )
        earlier_parity = max(
            earlier_parity,
            float(np.max(abs(np.asarray(native) - t["asymmetric_predictions"]["1.0"]))),
        )
    for scope, saved in {
        "global": selection["global"],
        **selection["personal"],
    }.items():
        cohort = (
            tuned
            if scope == "global"
            else [t for t in tuned if t["participant"] == scope]
        )
        targets, weights, ordinary, asymmetric = [], [], {}, {}
        for t in cohort:
            q = source.loc[t["validation_ids"]]
            if not (
                q.split.eq("train").all()
                and q.participant_id.eq(t["participant"]).all()
                and q.session_order_end.max() < cutoff
                and q.report_order.max() < cutoff
            ):
                raise ValueError("Selection contains future/other-player answers")
            if len(t["folds"]) != 3:
                raise ValueError("Expected three chronological earlier folds")
            for fold in t["folds"]:
                tr, va = (
                    source.loc[fold["training_ids"]],
                    source.loc[fold["validation_ids"]],
                )
                if not (
                    tr.report_order.max() < va.session_order_start.min()
                    and tr.session_order_end.max() < va.session_order_start.min()
                    and set(tr.session_id).isdisjoint(va.session_id)
                ):
                    raise ValueError("A fitting fold crosses its forecast cutoff")
            targets.extend(q.target_native.to_numpy(float))
            w = 1 / q.groupby("session_id").sample_id.transform("size").to_numpy(float)
            weights.extend(w / w.sum() / len(cohort))
            for row in t["ordinary_trials"]:
                k = json.dumps([row["family"], row["parameters"]], sort_keys=True)
                ordinary.setdefault(k, []).extend(row["prediction"])
            for ratio, values in t["asymmetric_predictions"].items():
                asymmetric.setdefault(ratio, []).extend(values)
        y, w = np.asarray(targets), np.asarray(weights)
        ordinary = {k: np.asarray(v) for k, v in ordinary.items()}
        asymmetric = {k: np.asarray(v) for k, v in asymmetric.items()}
        ordinary_stats = {k: stats(p - y, w) for k, p in ordinary.items()}
        forest = next(
            p for k, p in ordinary.items() if json.loads(k)[0] == "random_forest"
        )
        for ratio, p in asymmetric.items():
            for metric, value in stats(p - y, w).items():
                check(value, saved["upper_stats"][ratio][metric])
                earlier_checks += 1
        for trial in saved["pair_trials"]:
            upper, lower = (
                saved["upper_stats"][trial["ratio"]],
                ordinary_stats[trial["lower"]],
            )
            if not (
                float(trial["ratio"]) > 1
                and upper["bias"] > 0
                and upper["over_fraction"] > 0.5
                and lower["bias"] < 0
                and lower["under_fraction"] > 0.5
            ):
                raise ValueError("A selected pair is not earlier over/under biased")
            error = (
                trial["upper_weight"] * asymmetric[trial["ratio"]]
                + (1 - trial["upper_weight"]) * ordinary[trial["lower"]]
                - y
            )
            for metric, value in stats(error, w).items():
                check(value, trial[metric])
                earlier_checks += 1
        for trial in saved["replacement_trials"]:
            upper = saved["upper_stats"][trial["ratio"]]
            if not (
                float(trial["ratio"]) > 1
                and upper["bias"] > 0
                and upper["over_fraction"] > 0.5
            ):
                raise ValueError(
                    "A selected replacement is not an earlier overpredictor"
                )
            for metric, value in stats(
                (forest + asymmetric[trial["ratio"]]) / 2 - y, w
            ).items():
                check(value, trial[metric])
                earlier_checks += 1
        for name, choice in saved["choices"].items():
            eligible = (
                saved["replacement_trials"]
                if name == "rf_replacement"
                else [
                    t
                    for t in saved["pair_trials"]
                    if name != "same_svr_pair"
                    or json.loads(t["lower"])[0] == "linear_svr"
                ]
            )
            expected = (
                min(
                    eligible,
                    key=lambda t: (t["mae"], t["mse"], json.dumps(t, sort_keys=True)),
                )
                if eligible
                else None
            )
            if choice != expected:
                raise ValueError("Choice is not the earlier-only optimum")
    histories, arithmetic = 0, 0
    original_refs = pd.read_csv(
        ROOT / "reports/forced-upper-blends-2026-12-02/predictions.csv"
    )
    original_refs = original_refs.set_index(["policy", "sample_id"]).prediction_native
    for result in (load(p) for p in (output / "replay-checkpoints").glob("*.json")):
        player = result["participant"]
        own = data.loc[data.participant_id.eq(player)].sort_values(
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
                and t.report_order.max() < q.session_order_start.min()
                and t.session_order_end.max() < q.session_order_start.min()
            ):
                raise ValueError("Replay used the wrong causal prefix")
            history.extend(q.sample_id.tolist())
            histories += 1
        for diagnostics in result["optimizer_diagnostics"]:
            for fit in diagnostics["fits"].values():
                if not fit["solver_success"] or not np.isfinite(fit["objective"]):
                    raise ValueError("An outer optimizer failed")
                optimizer_count += 1
                max_gradient = max(max_gradient, fit["gradient_max_abs"])
        parts = {
            (r["sample_id"], r["key"]): r["prediction"]
            for r in result["component_forecasts"]
        }
        forest_key = next(k for _, k in parts if k.startswith('["random_forest",'))
        for row in result["forecasts"]:
            name, sid = row["policy"], row["sample_id"]
            if name in {
                "current_rf_svr",
                "prior_natural_opposite",
                "prior_quantile_pair",
            }:
                original_name = {
                    "current_rf_svr": "current_rf_svr",
                    "prior_natural_opposite": "prior_opposite_personal",
                    "prior_quantile_pair": "global_quantile",
                }[name]
                check(
                    row["prediction_native"],
                    float(original_refs.loc[original_name, sid]),
                )
                arithmetic += 1
                continue
            if name.startswith("fixed_rf_internal_ratio_"):
                ratio = name.removeprefix("fixed_rf_internal_ratio_")
                expected = (
                    parts[sid, forest_key] + parts[sid, f"internal_ratio:{ratio}"]
                ) / 2
            else:
                scope, label = name.split("_", 1)
                chosen = (
                    selection["global"]
                    if scope == "global"
                    else selection["personal"][player]
                )
                plan = plans[player][name]
                if plan != chosen["choices"][label]:
                    raise ValueError("Replay plan differs from earlier selection")
                if plan is None:
                    if not row["fallback"]:
                        raise ValueError("A missing pair is not explicitly flagged")
                    check(
                        row["prediction_native"],
                        float(original_refs.loc["current_rf_svr", sid]),
                    )
                    arithmetic += 1
                    continue
                upper = parts[sid, f"internal_ratio:{plan['ratio']}"]
                expected = (
                    (parts[sid, forest_key] + upper) / 2
                    if label == "rf_replacement"
                    else plan["upper_weight"] * upper
                    + (1 - plan["upper_weight"]) * parts[sid, plan["lower"]]
                )
            check(row["prediction_native"], expected)
            arithmetic += 1
    forecasts, scores = (
        pd.read_csv(output / "predictions.csv"),
        load(output / "scores.json"),
    )
    expected_ids = set(data.loc[data.split.eq("test"), "sample_id"])
    metric_count = 0
    for name, score in scores.items():
        part = forecasts.loc[forecasts.policy.eq(name)]
        if part.sample_id.duplicated().any() or set(part.sample_id) != expected_ids:
            raise ValueError("Later reports differ between policies")
        for metric, value in independent_metrics(
            source.loc[part.sample_id], part.prediction_native.to_numpy()
        ).items():
            if value is not None:
                check(value, score[metric])
            elif score[metric] is not None:
                raise ValueError("Unexpected available metric")
            metric_count += 1
    wide = forecasts.pivot(
        index="sample_id", columns="policy", values="prediction_native"
    )
    parity = float(abs(wide.current_rf_svr - wide["fixed_rf_internal_ratio_1.0"]).max())
    if parity > 0.001:
        raise ValueError("Equal-cost control is too far from the native solver")
    return {
        "earlier_metrics_recomputed": earlier_checks,
        "frozen_earlier_choices_verified": True,
        "forecast_arithmetic_checks": arithmetic,
        "histories_checked": histories,
        "later_metrics_recomputed": metric_count,
        "successful_optimizer_fits": optimizer_count,
        "maximum_optimizer_gradient": max_gradient,
        "native_control_max_earlier_component_difference": earlier_parity,
        "native_control_max_later_blend_difference": parity,
        "all_source_checksums_match": True,
    }, scores


def report(output, scores, audit):
    lines = [
        "# Internal asymmetric SVR training",
        "",
        "A custom experimental linear SVR changes its fitting objective to make underprediction more expensive. No constant is added to its output. Coefficients and the intercept are jointly optimized from unchanged genuine answers. C remains 0.3 and epsilon 0.05. The under/over cost ratios tested are 1, 2, 4, 9 and 16.",
        "",
        "For residual excesses u=max(y-f-epsilon,0) and o=max(f-y-epsilon,0), the objective is 0.5*(||coef||²+intercept²)+C*sum(session_weight*(2*r/(1+r)*u²+2/(1+r)*o²)). Side costs sum to two, preserving the overall C scale while changing their relative cost. At r=1 this is the ordinary squared-epsilon LinearSVR objective, including its penalized intercept. The custom convex L-BFGS solver is separate from sklearn's native LIBLINEAR solver.",
        "",
        "Independent tests compare the analytic gradient with finite differences and the equal-cost fit with native LinearSVR at tight tolerance. Synthetic checks show slopes change, so this is not just an output offset. The replay equal-cost control differs from the original default-tolerance blend by at most "
        + f"{audit['native_control_max_later_blend_difference']:.6f} points; this numerical difference is reported rather than claimed as exact parity.",
        "",
        "All models receive the same 26 measured inputs, training-only session-weighted scaling and session weights. Three earlier whole-session folds select ratios, partners and blend weights globally or per player. All selection precedes the common first outer date. Modified branches must actually have positive earlier mean error and a majority of overpredictions to qualify for selected pairs/replacements. Fixed ratio rows are prespecified sensitivity controls. Weights and choices remain frozen during later predict–reveal–refit.",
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
    lines += [
        "",
        "The internal modification makes estimates tend higher, but all tested asymmetric variants increase later MAE relative to the current RF/SVR reference. It can reduce high-report underestimation while increasing average error. Pairing an internally high predictor with a predictor that was low earlier does not guarantee opposite errors on later sessions. No model is promoted.",
        "",
        "Scope: five people and the same 136 repeatedly reused whole-session exertion outcomes. This is not fresh independent validation or current-fatigue accuracy. Dates establish ordering, not independently verified sensor/report availability. Genuine labels, serving models, measured-player stores and live services remain unchanged.",
        "",
        f"Independent audit checked {audit['earlier_metrics_recomputed']} earlier metrics and all choices, {audit['forecast_arithmetic_checks']} blend values, {audit['histories_checked']} expanding histories and {audit['later_metrics_recomputed']} later metrics. All {audit['successful_optimizer_fits']} optimizer fits succeeded; maximum recorded gradient magnitude {audit['maximum_optimizer_gradient']:.6g}.",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/internal-asymmetric-svr-2026-12-02",
    )
    args = parser.parse_args()
    audit, scores = verify(args.output)
    report(args.output, scores, audit)
    (args.output / "independent-verification.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    print(json.dumps(audit, indent=2))
    print(f"Report: {args.output / 'REPORT.md'}")


if __name__ == "__main__":
    main()
