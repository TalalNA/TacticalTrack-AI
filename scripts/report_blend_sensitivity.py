"""Independently audit and summarize an offline blend-sensitivity experiment."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fatigue_dataset import read_package

ROOT = Path(__file__).resolve().parents[1]
TRACK = "soccermon_session_rpe"


def load(path):
    return json.loads(path.read_text())


def independent_metrics(frame, prediction):
    """Recalculate from session means, then person means; no scorer reuse."""
    frame = frame.copy()
    prediction = np.asarray(prediction, float)
    if (
        prediction.shape != (len(frame),)
        or not np.isfinite(prediction).all()
        or ((prediction < 0) | (prediction > 10)).any()
    ):
        raise ValueError("Invalid bounded report predictions")
    frame["error"] = prediction - frame.target_native.to_numpy(float)
    frame["absolute"] = abs(frame.error)
    frame["squared"] = frame.error**2
    frame["within"] = frame.absolute <= 1
    sessions = frame.groupby(["participant_id", "session_id"])[
        ["absolute", "squared", "error", "within"]
    ].mean()
    people = sessions.groupby("participant_id").mean()
    severe = []
    for _, group in frame.groupby("participant_id"):
        w = 1 / group.groupby("session_id").sample_id.transform("size").to_numpy(float)
        high = group.target_native.to_numpy(float) > 6
        if high.any():
            severe.append(
                float(np.average(group.error.to_numpy()[high] < -1, weights=w[high]))
            )
    return {
        "mae_scale_points_0_10": float(people.absolute.mean()),
        "rmse_scale_points_0_10": float(np.sqrt(people.squared.mean())),
        "bias_scale_points_0_10": float(people.error.mean()),
        "within_one_scale_point_fraction": float(people.within.mean()),
        "high_report_underestimated_over_one_scale_point_fraction": float(
            np.mean(severe)
        )
        if severe
        else None,
    }


def verify(output, dataset):
    provenance, scores = load(output / "provenance.json"), load(output / "scores.json")
    for relative, expected in provenance["sha256"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Experiment input/source hash changed: {relative}")
    data, _ = read_package(dataset)
    data = data.loc[data.track_id.eq(TRACK) & data.benchmark_eligible].copy()
    for key in ("session_order_start", "session_order_end", "report_order"):
        data[key] = pd.to_datetime(data[key], utc=True)
    source = data.set_index("sample_id", drop=False)
    cutoff = pd.Timestamp(provenance["common_selection_cutoff"])
    if cutoff != data.loc[data.split.eq("test"), "session_order_start"].min():
        raise ValueError("Wrong common tuning cutoff")
    checkpoints = {}
    for folder in ("screen-checkpoints", "tuning-checkpoints", "replay-checkpoints"):
        checkpoints[folder] = {
            c["participant"]: c
            for c in (load(p) for p in (output / folder).glob("*.json"))
        }
        if set(checkpoints[folder]) != set(data.participant_id):
            raise ValueError("Missing or extra player checkpoint")
    fold_count, replay_count = 0, 0
    for person in sorted(data.participant_id.unique()):
        for folder in ("screen-checkpoints", "tuning-checkpoints"):
            folds = checkpoints[folder][person]["folds"]
            if len(folds) != 3:
                raise ValueError("Expected three earlier folds")
            for fold in folds:
                t, q = (
                    source.loc[fold["training_ids"]],
                    source.loc[fold["validation_ids"]],
                )
                if not (
                    t.participant_id.eq(person).all()
                    and q.participant_id.eq(person).all()
                    and t.split.eq("train").all()
                    and q.split.eq("train").all()
                    and set(t.session_id).isdisjoint(q.session_id)
                    and t.session_order_end.max() < q.session_order_start.min()
                    and t.report_order.max() < q.session_order_start.min()
                    and q.session_order_end.max() < cutoff
                    and q.report_order.max() < cutoff
                ):
                    raise ValueError(
                        "Earlier selection leaks a person, session or answer"
                    )
                fold_count += 1
        if (
            checkpoints["screen-checkpoints"][person]["folds"]
            != checkpoints["tuning-checkpoints"][person]["folds"]
        ):
            raise ValueError("Screening and tuning used different folds")
        own = data.loc[data.participant_id.eq(person)].sort_values(
            ["session_order_start", "report_order", "sample_id"]
        )
        history = own.loc[own.split.eq("train")].sample_id.tolist()
        sessions = list(own.loc[own.split.eq("test")].groupby("session_id", sort=False))
        audits = checkpoints["replay-checkpoints"][person]["audit"]
        if len(audits) != len(sessions):
            raise ValueError("Missing forecast history")
        for audit, (_, answer) in zip(audits, sessions, strict=True):
            t = source.loc[history]
            if not (
                audit["training_ids"] == history
                and audit["forecast_ids"] == answer.sample_id.tolist()
                and t.session_order_end.max() < answer.session_order_start.min()
                and t.report_order.max() < answer.session_order_start.min()
            ):
                raise ValueError("Replay used the wrong earlier history")
            history += answer.sample_id.tolist()
            replay_count += 1
    forecasts = pd.read_csv(output / "predictions.csv")
    expected = set(data.loc[data.split.eq("test"), "sample_id"])
    checked = 0
    for policy, score in scores.items():
        part = forecasts.loc[forecasts.policy.eq(policy)]
        if part.sample_id.duplicated().any() or set(part.sample_id) != expected:
            raise ValueError("Policy forecast coverage differs")
        recomputed = independent_metrics(
            source.loc[part.sample_id], part.prediction_native.to_numpy()
        )
        for metric, actual in recomputed.items():
            if actual is None:
                if score[metric] is not None:
                    raise ValueError("Unexpected high-report metric")
            elif not np.isclose(actual, score[metric], atol=1e-12, rtol=0):
                raise ValueError(f"Metric mismatch: {policy}/{metric}")
            checked += 1
    prior = pd.read_csv(ROOT / "reports/offline-blend-test/predictions.csv")
    prior = prior.loc[prior.method.eq("blend_50_50")].set_index("sample_id")
    baseline = forecasts.loc[forecasts.policy.eq("baseline_50_50")].set_index(
        "sample_id"
    )
    if set(prior.index) != set(baseline.index):
        raise ValueError("Saved production replay has different coverage")
    difference = float(
        abs(
            baseline.prediction_native - prior.loc[baseline.index].prediction_native
        ).max()
    )
    if difference > 1e-12:
        raise ValueError("Production baseline is not reproduced")
    return {
        "independently_recomputed_aggregate_metrics": checked,
        "audited_selection_folds": fold_count,
        "audited_expanding_histories": replay_count,
        "production_replay_max_prediction_difference": difference,
        "all_input_and_source_hashes_match": True,
    }, scores


def make_report(output, scores, audit):
    recipes = load(output / "selected-recipes.json")
    screening = pd.read_csv(output / "feature-screen.csv")
    baseline = scores["baseline_50_50"]["mae_scale_points_0_10"]
    lines = [
        "# Blend parameter and feature sensitivity",
        "",
        "Recorded SoccerMon whole-session exertion from five people. All policies forecast the same 136 later sessions. These reused outcomes do not establish current-fatigue accuracy or fresh independent validation.",
        "",
        "All feature screening and parameter selection use three expanding earlier blocks per player, strictly before the common first test date, 16 July 2021. The selected settings are then frozen. During replay, each model forecasts a whole session before its genuine answer is revealed and used for the next refit. Each session has equal weight and aggregate metrics weight people equally.",
        "",
        "Screening covers all 26 individual removals, six grouped removals, 25%/50% SVR feature scaling for those same inputs/groups, and compact 8-input / workload 5-input profiles. Baseline plus two earlier-ranked removal profiles, one damping profile and both compact profiles enter joint search. SVR scaling happens after training-only weighted standardization; it changes regularization, not a guaranteed hard cap on the learned contribution. Forest inputs are undamped. Removing a group is a predictive sensitivity check, not a causal claim about physiology.",
        "",
        "Parameter grid: C = 0.01, 0.03, 0.1, 0.3, 1, 3; epsilon = 0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8; 12 forest recipes vary tree count, depth, leaf size and maximum features; RF blend weight = 0, 0.25, 0.5, 0.75, 1. Component outputs are bounded individually before blending. Solver convergence or unavailable inputs fail the run rather than silently dropping candidates.",
        "",
        "| Policy selected using earlier data | Later MAE /10 | RMSE /10 | Within one point | Bias | High-report underestimate >1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, score in sorted(
        scores.items(), key=lambda item: item[1]["mae_scale_points_0_10"]
    ):
        severe = score["high_report_underestimated_over_one_scale_point_fraction"]
        text = "unavailable" if severe is None else f"{severe:.1%}"
        lines.append(
            f"| {name} | {score['mae_scale_points_0_10']:.6f} | {score['rmse_scale_points_0_10']:.6f} | {score['within_one_scale_point_fraction']:.1%} | {score['bias_scale_points_0_10']:.6f} | {text} |"
        )
    winner = min(
        (name for name in scores if name != "historical_mean"),
        key=lambda name: scores[name]["mae_scale_points_0_10"],
    )
    best = scores[winner]["mae_scale_points_0_10"]
    base_people = {
        p["participant_id"]: p["mae_scale_points_0_10"]
        for p in scores["baseline_50_50"]["per_person"]
    }
    changes = [
        p["mae_scale_points_0_10"] - base_people[p["participant_id"]]
        for p in scores[winner]["per_person"]
    ]
    better, worse = sum(d < 0 for d in changes), sum(d > 0 for d in changes)
    original_rmse = scores["baseline_50_50"]["rmse_scale_points_0_10"]
    selected_rmse = scores[winner]["rmse_scale_points_0_10"]
    lines += [
        "",
        f"The lowest observed later MAE among these prespecified policies is {winner}: {best:.6f}, versus the serving-recipe control {baseline:.6f}. The observed relative reduction is {100 * (baseline - best) / baseline:.2f}%. Selecting this row after examining the reused later period is exploratory; it does not authorize a serving-policy change.",
        "",
        f"For {winner}, {better} players have lower MAE and {worse} have higher MAE than the serving control. Aggregate RMSE changes from {original_rmse:.6f} to {selected_rmse:.6f}. The absolute MAE reduction is {baseline - best:.6f} scale points. The serving recipe remains unchanged; matched current-fatigue labels and independent evaluation are still required before any promotion.",
        "",
        "## Feature screening on earlier sessions",
        "",
        "Negative deltas mean lower earlier-validation MAE than the full-input production recipe. These are tuning scores; later performance is reported separately above. Correlated inputs can substitute for each other, so a small removal effect does not establish that a physical quantity is unimportant.",
        "",
        "| Earlier-ranked variant | Earlier MAE /10 | Difference from all inputs |",
        "|---|---:|---:|",
    ]
    for _, row in screening.head(12).iterrows():
        lines.append(
            f"| {row['profile']} | {row['mae']:.6f} | {row['mae_delta_vs_all']:+.6f} |"
        )
    lines += [
        "",
        "## Selected global recipes",
        "",
        "RF settings are [trees, maximum depth, minimum leaf observations, maximum feature fraction]. SVR settings are [C, epsilon]. The fraction shown is the RF contribution; SVR receives one minus that fraction.",
        "",
    ]
    first = recipes[sorted(recipes)[0]]
    for name, value in first.items():
        if name.endswith("personal"):
            continue
        lines.append(
            f"- {name}: profile `{value['profile']}`; RF `{value['rf']}`; SVR `{value['svr']}`; RF weight `{value['rf_weight']}`."
        )
    lines += [
        "",
        "## Verification and limits",
        "",
        f"Independent audit: {audit['independently_recomputed_aggregate_metrics']} aggregate metrics, {audit['audited_selection_folds']} earlier folds, and {audit['audited_expanding_histories']} expanding forecast histories. Production-control maximum prediction difference: {audit['production_replay_max_prediction_difference']:.3g}. Input/source checksums match.",
        "",
        "Five people remain five independent people. Hyperparameter search and feature screening can overfit earlier validation. The joint search is a two-stage shortlist, not an exhaustive search of all possible feature combinations. Dates establish ordering; actual sensor/report availability times are not independently verified. Continuous feedback replay is not a no-feedback game test. No measured player store, serving artifact or running service was changed.",
        "",
        "Saved files: feature-screen.csv contains every screened variant; parameter-grid.csv contains equal-person earlier scores for every shortlisted joint recipe; selected-recipes.json contains the frozen global and personal plans; per-player.csv and scores.json contain detailed later metrics. Checkpoints preserve all inner trials, exact fold IDs and forecast histories.",
        "",
        "Parameter semantics: https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVR.html . Scaling background: https://scikit-learn.org/stable/auto_examples/preprocessing/plot_scaling_importance.html .",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines))
    return winner


def plot_results(output, scores):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = pd.read_csv(output / "parameter-grid.csv")
    grid["rf"] = grid.rf.map(json.loads)
    grid["svr"] = grid.svr.map(json.loads)
    part = grid.loc[
        grid.profile.eq("all")
        & grid.rf_weight.eq(0.5)
        & grid.rf.map(lambda value: value == [250, 2, 8, 1.0])
    ].copy()
    part["C"] = part.svr.map(lambda value: value[0])
    part["epsilon"] = part.svr.map(lambda value: value[1])
    epsilons = sorted(part.epsilon.unique())
    fig, axes = plt.subplots(
        1, 3, figsize=(20, 7), gridspec_kw={"width_ratios": [1, 1.2, 1.4]}
    )
    for c, group in part.groupby("C"):
        group = group.sort_values("epsilon")
        axes[0].plot(range(len(epsilons)), group.mae, marker="o", label=f"C={c:g}")
    axes[0].set_xticks(range(len(epsilons)), [f"{e:g}" for e in epsilons], rotation=45)
    axes[0].set_xlabel("SVR epsilon")
    axes[0].set_ylabel("Earlier-validation MAE /10")
    axes[0].set_title("Epsilon and C: earlier data only")
    axes[0].legend(fontsize=9)
    screen = pd.read_csv(output / "feature-screen.csv")
    screen = screen.loc[screen.profile.str.startswith("drop:")]
    screen = pd.concat([screen.head(5), screen.tail(3)]).sort_values("mae_delta_vs_all")
    labels = [
        value.replace("drop:", "")
        .replace("group_", "group: ")
        .replace("soc_", "")
        .replace("_", " ")
        for value in screen.profile
    ]
    axes[1].barh(
        labels,
        screen.mae_delta_vs_all,
        color=["#19756f" if v < 0 else "#b85246" for v in screen.mae_delta_vs_all],
    )
    axes[1].invert_yaxis()
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("Earlier MAE change after removing input(s)")
    axes[1].set_title("Feature removal: earlier data only")
    rows = sorted(
        [
            (name, score["mae_scale_points_0_10"])
            for name, score in scores.items()
            if name != "historical_mean"
        ],
        key=lambda item: item[1],
    )
    baseline = scores["baseline_50_50"]["mae_scale_points_0_10"]
    axes[2].barh(
        [name.replace("_", " ") for name, _ in rows],
        [value for _, value in rows],
        color=["#19756f" if value < baseline else "#7b8794" for _, value in rows],
    )
    axes[2].invert_yaxis()
    axes[2].axvline(
        baseline, color="#b85246", linestyle="--", label="Production recipe"
    )
    axes[2].set_xlabel("MAE /10 (lower is better)")
    axes[2].set_title("Frozen selections: reused later sessions")
    axes[2].legend(fontsize=9)
    for index, (_, value) in enumerate(rows):
        axes[2].text(value + 0.002, index, f"{value:.4f}", va="center", fontsize=8)
    axes[2].set_xlim(0, max(value for _, value in rows) + 0.09)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("RF–Linear SVR sensitivity on recorded session exertion", fontsize=16)
    fig.text(
        0.5,
        0.02,
        "Five people · 136 reused later sessions · All selection precedes the common test cutoff · Current-fatigue accuracy remains unvalidated",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(output / "sensitivity-summary.png", dpi=170)
    fig.savefig(output / "sensitivity-summary.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/blend-sensitivity-2026-12-02"
    )
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data/benchmarks/fatigue-suite-v2"
    )
    args = parser.parse_args()
    audit, scores = verify(args.output, args.dataset)
    winner = make_report(args.output, scores, audit)
    plot_results(args.output, scores)
    audit["lowest_observed_later_mae_policy"] = winner
    audit["serving_policy_changed"] = False
    (args.output / "independent-verification.json").write_text(
        json.dumps(audit, indent=2) + "\n"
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
