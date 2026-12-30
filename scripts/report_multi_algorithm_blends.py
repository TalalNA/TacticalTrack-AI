"""Audit saved cross-family forecasts and separate selection from hindsight."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fatigue_dataset import read_package
from report_blend_sensitivity import independent_metrics
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text())


def key(family, parameters):
    return json.dumps([family, parameters], sort_keys=True)


def compare(actual, expected):
    if not np.isclose(actual, expected, atol=1e-12, rtol=0):
        raise ValueError(f"Independent score mismatch: {actual} versus {expected}")


def verify(output, dataset):
    provenance = load(output / "provenance.json")
    for relative, expected in provenance["sha256"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed source/data: {relative}")
    data, _ = read_package(dataset)
    data = data.loc[
        data.track_id.eq("soccermon_session_rpe") & data.benchmark_eligible
    ].copy()
    for column in ("session_order_start", "session_order_end", "report_order"):
        data[column] = pd.to_datetime(data[column], utc=True)
    source = data.set_index("sample_id", drop=False)
    cutoff = pd.Timestamp(provenance["common_selection_cutoff"])
    if cutoff != data.loc[data.split.eq("test"), "session_order_start"].min():
        raise ValueError("Wrong common tuning cutoff")
    tunings = {
        t["participant"]: t
        for t in (load(p) for p in (output / "tuning-checkpoints").glob("*.json"))
    }
    replays = {
        t["participant"]: t
        for t in (load(p) for p in (output / "replay-checkpoints").glob("*.json"))
    }
    plans = load(output / "all-replay-plans.json")
    if (
        set(tunings) != set(data.participant_id)
        or set(replays) != set(tunings)
        or set(plans) != set(tunings)
    ):
        raise ValueError("Incomplete participant coverage")
    fold_count, history_count, arithmetic_count, inner_metric_count = 0, 0, 0, 0
    component_errors = {}
    for person, tuning in tunings.items():
        if len(tuning["folds"]) != 3:
            raise ValueError("Expected three common earlier folds")
        validation_ids = []
        for fold in tuning["folds"]:
            training, query = (
                source.loc[fold["training_ids"]],
                source.loc[fold["validation_ids"]],
            )
            if not (
                training.participant_id.eq(person).all()
                and query.participant_id.eq(person).all()
                and training.split.eq("train").all()
                and query.split.eq("train").all()
                and set(training.session_id).isdisjoint(query.session_id)
                and training.session_order_end.max() < query.session_order_start.min()
                and training.report_order.max() < query.session_order_start.min()
                and query.session_order_end.max() < cutoff
                and query.report_order.max() < cutoff
            ):
                raise ValueError("Tuning chronology/person leakage")
            validation_ids.extend(fold["validation_ids"])
            fold_count += 1
        if validation_ids != tuning["validation_ids"]:
            raise ValueError("Inner forecasts have different validation IDs")
        query = source.loc[validation_ids]
        w = 1 / query.groupby("session_id").sample_id.transform("size").to_numpy(float)
        for trial in tuning["trials"]:
            prediction = np.asarray(trial["prediction"], float)
            if (
                prediction.shape != (len(query),)
                or not np.isfinite(prediction).all()
                or ((prediction < 0) | (prediction > 10)).any()
            ):
                raise ValueError("Invalid inner component forecasts")
            error = prediction - query.target_native.to_numpy(float)
            mae, mse = (
                float(np.average(abs(error), weights=w)),
                float(np.average(error**2, weights=w)),
            )
            compare(mae, trial["mae"])
            compare(mse, trial["mse"])
            component_errors.setdefault(
                key(trial["family"], trial["parameters"]), []
            ).append((mae, mse))
            inner_metric_count += 2
        own = data.loc[data.participant_id.eq(person)].sort_values(
            ["session_order_start", "report_order", "sample_id"]
        )
        history = own.loc[own.split.eq("train")].sample_id.tolist()
        sessions = list(own.loc[own.split.eq("test")].groupby("session_id", sort=False))
        if len(replays[person]["audit"]) != len(sessions):
            raise ValueError("Missing outer histories")
        for audit, (_, answer) in zip(replays[person]["audit"], sessions, strict=True):
            training = source.loc[history]
            if not (
                audit["training_ids"] == history
                and audit["forecast_ids"] == answer.sample_id.tolist()
                and training.session_order_end.max() < answer.session_order_start.min()
                and training.report_order.max() < answer.session_order_start.min()
            ):
                raise ValueError("Outer forecast history differs")
            history += answer.sample_id.tolist()
            history_count += 1
        components = pd.DataFrame(replays[person]["component_forecasts"])
        if components.duplicated(["sample_id", "component_key"]).any():
            raise ValueError("Duplicated component forecasts")
        matrix = components.pivot(
            index="sample_id", columns="component_key", values="prediction"
        )
        for forecast in replays[person]["forecasts"]:
            if forecast["policy"] == "historical_mean":
                continue
            plan = plans[person][forecast["policy"]]
            if not np.isclose(
                sum(plan["weights"].values()), 1, atol=1e-12, rtol=0
            ) or any(v <= 0 for v in plan["weights"].values()):
                raise ValueError("Blend is not convex")
            value = sum(
                fraction
                * matrix.loc[
                    forecast["sample_id"], key(family, plan["components"][family])
                ]
                for family, fraction in plan["weights"].items()
            )
            compare(value, forecast["prediction_native"])
            arithmetic_count += 1
    selection = load(output / "selection-trials.json")
    for trial in selection["component_trials"]:
        values = component_errors[key(trial["family"], trial["parameters"])]
        if len(values) != len(tunings):
            raise ValueError("Component did not cover all players")
        compare(float(np.mean([v[0] for v in values])), trial["mae"])
        compare(float(np.mean([v[1] for v in values])), trial["mse"])
        inner_metric_count += 2
    # Independently recompute all saved mixture-selection errors from the
    # earlier component predictions, for global and personal parameter plans.
    global_mae, global_mse = [], []
    global_trials = selection["global_blend_trials"]
    for person, tuning in tunings.items():
        query = source.loc[tuning["validation_ids"]]
        w = 1 / query.groupby("session_id").sample_id.transform("size").to_numpy(float)
        for mode, trials in (
            ("global", global_trials),
            ("personal", selection["personal_blend_trials"][person]),
        ):
            components = plans[person][f"{mode}_best_blend"]["components"]
            families = list(components)
            predictions = np.array(
                [
                    next(
                        t["prediction"]
                        for t in tuning["trials"]
                        if key(t["family"], t["parameters"]) == key(f, components[f])
                    )
                    for f in families
                ]
            )
            coefficients = np.array(
                [[t["weights"].get(f, 0) for f in families] for t in trials]
            )
            errors = coefficients @ predictions - query.target_native.to_numpy(float)
            maes, mses = (
                np.average(abs(errors), axis=1, weights=w),
                np.average(errors**2, axis=1, weights=w),
            )
            if mode == "global":
                global_mae.append(maes)
                global_mse.append(mses)
            else:
                np.testing.assert_allclose(
                    maes, [t["mae"] for t in trials], atol=1e-12, rtol=0
                )
                np.testing.assert_allclose(
                    mses, [t["mse"] for t in trials], atol=1e-12, rtol=0
                )
                inner_metric_count += 2 * len(trials)
    np.testing.assert_allclose(
        np.mean(global_mae, axis=0),
        [t["mae"] for t in global_trials],
        atol=1e-12,
        rtol=0,
    )
    np.testing.assert_allclose(
        np.mean(global_mse, axis=0),
        [t["mse"] for t in global_trials],
        atol=1e-12,
        rtol=0,
    )
    inner_metric_count += 2 * len(global_trials)
    # Confirm that the saved policies really are the earlier minima, rather
    # than recipes chosen after inspecting the later period.
    for person in plans:
        for mode, trials in (
            ("global", global_trials),
            ("personal", selection["personal_blend_trials"][person]),
        ):
            for label, size in (
                ("single", 1),
                ("pair", 2),
                ("triple", 3),
                ("blend", None),
            ):
                eligible = [
                    t
                    for t in trials
                    if (len(t["weights"]) == size if size else len(t["weights"]) > 1)
                ]
                chosen = min(
                    eligible,
                    key=lambda t: (
                        t["mae"],
                        t["mse"],
                        t["weights"] != {"random_forest": 0.5, "linear_svr": 0.5},
                        json.dumps(t["weights"], sort_keys=True),
                    ),
                )
                saved = plans[person][f"{mode}_best_{label}"]
                if saved["weights"] != chosen["weights"]:
                    raise ValueError("Saved blend is not the earlier-selected recipe")
                compare(saved["mae"], chosen["mae"])
                compare(saved["mse"], chosen["mse"])
    forecasts, scores = (
        pd.read_csv(output / "predictions.csv"),
        load(output / "scores.json"),
    )
    expected = set(data.loc[data.split.eq("test"), "sample_id"])
    metric_count = 0
    for policy, score in scores.items():
        part = forecasts.loc[forecasts.policy.eq(policy)]
        if part.sample_id.duplicated().any() or set(part.sample_id) != expected:
            raise ValueError("Policies have different later report coverage")
        for metric, actual in independent_metrics(
            source.loc[part.sample_id], part.prediction_native.to_numpy()
        ).items():
            if actual is None:
                if score[metric] is not None:
                    raise ValueError("Wrong unavailable metric")
            else:
                compare(actual, score[metric])
            metric_count += 1
    prior = (
        pd.read_csv(ROOT / "reports/offline-blend-test/predictions.csv")
        .query("method == 'blend_50_50'")
        .set_index("sample_id")
    )
    baseline = forecasts.query("policy == 'current_rf_svr'").set_index("sample_id")
    if set(prior.index) != set(baseline.index):
        raise ValueError("Production reference coverage differs")
    difference = float(
        abs(
            baseline.prediction_native - prior.loc[baseline.index].prediction_native
        ).max()
    )
    if difference > 1e-12:
        raise ValueError("Production replay differs")
    return {
        "audited_earlier_folds": fold_count,
        "audited_outer_histories": history_count,
        "independently_checked_blend_forecasts": arithmetic_count,
        "independently_recomputed_earlier_metrics": inner_metric_count,
        "independently_recomputed_later_metrics": metric_count,
        "production_baseline_max_difference": difference,
        "all_source_and_data_checksums_match": True,
    }, scores


def report(output, scores, audit):
    provenance, plans = (
        load(output / "provenance.json"),
        load(output / "selected-recipes.json"),
    )
    first = plans[sorted(plans)[0]]
    primary = [
        "current_rf_svr",
        "global_best_single",
        "global_best_pair",
        "global_best_triple",
        "global_best_blend",
        "personal_best_single",
        "personal_best_pair",
        "personal_best_triple",
        "personal_best_blend",
        "equal_all",
    ]
    pair_count = sum(name.startswith("equal_2:") for name in scores)
    triple_count = sum(name.startswith("equal_3:") for name in scores)
    lines = [
        "# Blends across algorithm families",
        "",
        f"{provenance['people']} recorded players, {provenance['later_reports']} identical later-session outcomes, {len(provenance['registry'])} model families, {pair_count} fixed equal pairs and {triple_count} fixed equal triples. Target: whole-session exertion, not current fatigue. The outer period has been reused; this is exploratory evidence.",
        "",
        "All components receive the same 26 measured inputs and training-only session-weighted scaler. Component settings and convex mixture weights are selected on three expanding earlier whole-session blocks, strictly before the common first outer date. Global choices weight people equally; personal choices use only that player's earlier labels. Selected recipes and weights remain fixed during the later predict–reveal–refit replay. Every component is finite-checked and bounded to 0–10 before blending.",
        "",
        "## Earlier-selected policies on later sessions",
        "",
        "These rows assess the full earlier-selection procedure. Other fixed blends below are descriptive comparisons, not independent confirmation of a newly selected winner.",
        "",
        "| Policy | MAE /10 | RMSE /10 | Within one point | Bias | High-report underestimate >1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in primary:
        s = scores[name]
        high = s["high_report_underestimated_over_one_scale_point_fraction"]
        high_text = "unavailable" if high is None else f"{high:.1%}"
        lines.append(
            f"| {name} | {s['mae_scale_points_0_10']:.6f} | {s['rmse_scale_points_0_10']:.6f} | {s['within_one_scale_point_fraction']:.1%} | {s['bias_scale_points_0_10']:.6f} | {high_text} |"
        )
    lines += ["", "## Globally selected component weights", ""]
    for name in (
        "global_best_single",
        "global_best_pair",
        "global_best_triple",
        "global_best_blend",
    ):
        text = "; ".join(
            f"{family}: {fraction:.1%}"
            for family, fraction in first[name]["weights"].items()
        )
        lines.append(f"- {name}: {text}.")
    lines += [
        "",
        "## Lowest fixed equal blends observed later",
        "",
        "This ranking uses already-consumed later outcomes and is explicitly post hoc. It must not be described as earlier-selected or used as fresh validation.",
        "",
        "| Fixed blend | Later MAE /10 | RMSE /10 |",
        "|---|---:|---:|",
    ]
    fixed = sorted(
        [(name, value) for name, value in scores.items() if name.startswith("equal_")],
        key=lambda item: item[1]["mae_scale_points_0_10"],
    )
    for name, s in fixed[:12]:
        lines.append(
            f"| {name} | {s['mae_scale_points_0_10']:.6f} | {s['rmse_scale_points_0_10']:.6f} |"
        )
    lines += [
        "",
        "## Standalone controls",
        "",
        "| Family | Later MAE /10 |",
        "|---|---:|",
    ]
    for name, s in sorted(
        [(name, value) for name, value in scores.items() if name.startswith("single:")],
        key=lambda item: item[1]["mae_scale_points_0_10"],
    ):
        lines.append(
            f"| {name.removeprefix('single:')} | {s['mae_scale_points_0_10']:.6f} |"
        )
    base = {
        p["participant_id"]: p["mae_scale_points_0_10"]
        for p in scores["current_rf_svr"]["per_person"]
    }
    contrasts = {}
    for name in primary:
        per_player_changes = {
            p["participant_id"]: p["mae_scale_points_0_10"] - base[p["participant_id"]]
            for p in scores[name]["per_person"]
        }
        differences = list(per_player_changes.values())
        contrasts[name] = {
            "mean_player_mae_change": float(np.mean(differences)),
            "players_better": sum(d < 0 for d in differences),
            "players_worse": sum(d > 0 for d in differences),
            "per_player_mae_changes": per_player_changes,
        }
    (output / "contrasts.json").write_text(json.dumps(contrasts, indent=2) + "\n")
    lines += [
        "",
        "## Verification and limits",
        "",
        f"Independent audit checked {audit['independently_checked_blend_forecasts']} blend calculations from saved components, {audit['independently_recomputed_earlier_metrics']} earlier metrics, {audit['independently_recomputed_later_metrics']} later aggregate metrics, {audit['audited_earlier_folds']} earlier folds and {audit['audited_outer_histories']} expanding histories. The current baseline matches its saved replay to {audit['production_baseline_max_difference']:.3g}.",
        "",
        "Five people remain five independent people. Repeatedly exploring the same outer period does not produce fresh evidence. Components are refitted after genuine earlier session answers; this does not validate a game with no feedback updates. Source dates establish ordering, not independently verified sensor/report availability. No new matching current-fatigue data were collected. No serving policy, artifact, player database or live service was changed.",
        "",
        "Unavailable requested families: "
        + json.dumps(provenance["unavailable_families"])
        + ".",
        "",
        "predictions.csv contains all later forecasts; scores.json and per-player.csv retain every metric and player result. Checkpoints contain inner component forecasts, trial settings, component outputs and exact historical IDs. selected-recipes.json contains global and per-player frozen choices. selection-trials.json retains every earlier weight comparison.",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines))


def plot(output, scores):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    primary = [
        "current_rf_svr",
        "global_best_pair",
        "global_best_triple",
        "global_best_blend",
        "personal_best_pair",
        "personal_best_triple",
        "personal_best_blend",
    ]
    fixed = sorted(
        [(name, value) for name, value in scores.items() if name.startswith("equal_")],
        key=lambda item: item[1]["mae_scale_points_0_10"],
    )[:7]
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    baseline = scores["current_rf_svr"]["mae_scale_points_0_10"]
    for axis, rows, title in (
        (
            axes[0],
            [(name, scores[name]) for name in primary],
            "Recipes selected using earlier data",
        ),
        (axes[1], fixed, "Lowest fixed blends observed later (post hoc)"),
    ):
        values = [s["mae_scale_points_0_10"] for _, s in rows]
        labels = [
            name.replace("equal_2:", "50/50: ")
            .replace("equal_3:", "Thirds: ")
            .replace("_", " ")
            .replace("+", " +\n")
            for name, _ in rows
        ]
        axis.barh(
            labels,
            values,
            color=["#16756f" if v < baseline else "#7c8794" for v in values],
        )
        axis.invert_yaxis()
        axis.axvline(baseline, color="#b65045", linestyle="--", label="Current RF/SVR")
        axis.set_xlim(0, max(values) + 0.08)
        axis.set_xlabel("Later-session MAE /10; lower is better")
        axis.set_title(title)
        axis.legend(loc="lower left")
        for index, value in enumerate(values):
            axis.text(value + 0.003, index, f"{value:.4f}", va="center", fontsize=9)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Blending other algorithms on recorded session exertion", fontsize=16)
    fig.text(
        0.5,
        0.02,
        "Five players · 136 reused later sessions · Current-fatigue accuracy remains unvalidated · Serving model unchanged",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(output / "blend-comparison.png", dpi=160)
    fig.savefig(output / "blend-comparison.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/multi-algorithm-blends-2026-12-02",
    )
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data/benchmarks/fatigue-suite-v2"
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        audit, scores = verify(args.output, args.dataset)
    report(args.output, scores, audit)
    plot(args.output, scores)
    (args.output / "independent-verification.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    versions = {}
    for name in ("xgboost", "xgboost-cpu", "catboost", "scikit-learn"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    (args.output / "optional-runtime-versions.json").write_text(
        json.dumps(versions, indent=2) + "\n"
    )
    (args.output / "sha256sums.json").write_text(
        json.dumps(
            {
                str(p.relative_to(args.output)): hashlib.sha256(
                    p.read_bytes()
                ).hexdigest()
                for p in sorted(args.output.rglob("*"))
                if p.is_file() and p.name != "sha256sums.json"
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(audit, indent=2))
    print(f"Report: {args.output / 'REPORT.md'}")


if __name__ == "__main__":
    main()
