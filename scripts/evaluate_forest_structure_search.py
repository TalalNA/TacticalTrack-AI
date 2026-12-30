"""Evaluate earlier-selected global and personal RF structures on later sessions."""

import hashlib
import importlib.metadata as metadata
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import replay_long_history as replay
from benchmark_fatigue_suite import DEFAULT_DATA
from benchmark_shared_personal import OUT as PREVIOUS
from benchmark_shared_personal import long_history
from fatigue_dataset import read_package, score_frame
from search_forest_structure import OUT, TRACK, forest
from sklearn.dummy import DummyRegressor


def job(variant, plan, person, data, spec, fingerprint):
    identity = person.participant_id.iloc[0]
    choice = plan["config_by_person"][identity]
    replay.OUT = OUT / f"replay-{variant}"
    replay.registry = lambda: {
        "exhaustive_rf": [forest(choice["depth"], choice["leaf"])],
        "random_forest_current": [forest(6, 3)],
        "mean": [DummyRegressor()],
    }
    return replay.replay_person(plan, person, data, spec, fingerprint)


def main():
    data, schema = read_package(DEFAULT_DATA)
    cohort = long_history(data, TRACK)
    spec = schema["tracks"][TRACK]
    provenance = json.loads((OUT / "provenance.json").read_text())
    plans = {
        "global": json.loads((OUT / "global-replay-plan.json").read_text()),
        "personal": json.loads((OUT / "replay-plan.json").read_text()),
    }
    fingerprint = hashlib.sha256(
        Path(__file__).read_bytes()
        + Path(replay.__file__).read_bytes()
        + (OUT / "provenance.json").read_bytes()
        + json.dumps(plans, sort_keys=True).encode()
    ).hexdigest()
    with ProcessPoolExecutor(
        max_workers=5, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [
            pool.submit(job, variant, plan, person, data, spec, fingerprint)
            for variant, plan in plans.items()
            for _, person in cohort.groupby("participant_id")
        ]
        for task in as_completed(jobs):
            print(task.result(), flush=True)
    indexed = cohort.set_index("sample_id", drop=False)
    expected = set(cohort.loc[cohort.split.eq("test"), "sample_id"])
    prior = pd.read_csv(
        PREVIOUS / "continuous-predictions.csv", float_precision="round_trip"
    )
    prior = prior.loc[
        prior.track.eq(TRACK) & prior.method.eq("personal_current_rf")
    ].set_index("sample_id")
    metrics = {}
    records = []
    baseline = None
    searches = [
        json.loads(p.read_text()) for p in (OUT / "search-checkpoints").glob("*.json")
    ]
    for variant, plan in plans.items():
        checkpoints = [
            json.loads(p.read_text())
            for p in (
                OUT / f"replay-{variant}" / "continuous-checkpoints" / TRACK / "motion"
            ).glob("*.json")
        ]
        assert {c["participant"] for c in checkpoints} == set(cohort.participant_id)
        for c in checkpoints:
            assert c["fingerprint"] == fingerprint and c["selection"] == plan
            for a in c["audit"]:
                assert a["own_latest_end"] < a["cutoff"]
        for method, label in [
            ("earlier_inner_selected", f"{variant}_three_fold_selected"),
            ("personal_current_rf", "current_depth6_leaf3"),
        ]:
            rows = [
                r
                for c in checkpoints
                for r in c["predictions"]
                if r["method"] == method
            ]
            assert (
                len(rows) == len(expected)
                and {r["sample_id"] for r in rows} == expected
            )
            if method == "personal_current_rf":
                for r in rows:
                    assert np.isclose(
                        r["prediction_native"],
                        prior.loc[r["sample_id"], "prediction_native"],
                        rtol=0,
                        atol=1e-12,
                    )
                if baseline is not None:
                    continue
                baseline = rows
            s = score_frame(
                indexed.loc[[r["sample_id"] for r in rows]],
                [r["prediction_native"] for r in rows],
                spec,
            )
            metrics[label] = s
            records.extend(dict(configuration=label, **r) for r in rows)
    # Context from exact earlier replays; the new grid does not choose from them.
    context_files = [
        (
            "depth6_leaf5",
            "reports/random-forest-leaf-ablation/metrics.json",
            "depth6_leaf5",
        ),
        (
            "depth6_leaf8",
            "reports/random-forest-leaf-8-ablation/metrics.json",
            "depth6_leaf8",
        ),
        (
            "previous_depth3_leaf5",
            "reports/random-forest-leaf-ablation/metrics.json",
            "depth3_leaf5_previous",
        ),
    ]
    for label, path, key in context_files:
        file = Path(path)
        if file.exists():
            metrics[label] = json.loads(file.read_text())["configurations"][key]
    comparisons = {}
    rng = np.random.default_rng(42)
    base = {
        p["participant_id"]: p["mae_scale_points_0_10"]
        for p in metrics["current_depth6_leaf3"]["per_person"]
    }
    for variant in plans:
        r = metrics[f"{variant}_three_fold_selected"]
        new = {p["participant_id"]: p["mae_scale_points_0_10"] for p in r["per_person"]}
        diff = np.array([new[p] - base[p] for p in sorted(base)])
        ci = np.quantile(
            rng.choice(diff, size=(10000, len(diff)), replace=True).mean(axis=1),
            [0.025, 0.975],
        ).tolist()
        comparisons[variant] = dict(
            mae_difference=float(diff.mean()),
            percent_mae_reduction=100
            * (
                metrics["current_depth6_leaf3"]["mae_scale_points_0_10"]
                - r["mae_scale_points_0_10"]
            )
            / metrics["current_depth6_leaf3"]["mae_scale_points_0_10"],
            people_better=int((diff < 0).sum()),
            people_worse=int((diff > 0).sum()),
            paired_person_bootstrap_95_interval=ci,
        )
    # Verify every tuning and validation label predates the earliest outer test.
    common = provenance["common_tuning_cutoff"]
    for c in searches:
        tuning = indexed.loc[c["tuning_ids"]]
        assert (tuning.session_order_end < common).all() and (
            tuning.report_order < common
        ).all()
        assert c["raw_integer_settings"] == provenance["raw_grid_per_person"]
        assert (
            sum(t["equivalent_integer_settings"] for t in c["trials"])
            == provenance["raw_grid_per_person"]
        )
        for fold in c["inner_folds"]:
            a, b = (
                indexed.loc[fold["training_ids"]],
                indexed.loc[fold["validation_ids"]],
            )
            assert a.session_order_end.max() < b.session_order_start.min()
            assert not set(a.session_id) & set(b.session_id)
        s = score_frame(
            indexed.loc[c["chosen_validation_ids"]],
            c["chosen_validation_predictions"],
            spec,
        )
        assert np.isclose(
            s["mae_scale_points_0_10"], c["chosen"]["inner_mae"], atol=1e-12, rtol=0
        )
    verification = dict(
        raw_integer_grid_per_person=provenance["raw_grid_per_person"],
        raw_setting_person_evaluations=sum(c["raw_integer_settings"] for c in searches),
        fitted_effective_setting_person_evaluations=sum(
            c["effective_settings"] for c in searches
        ),
        forward_validation_folds=3,
        trees_per_fit=250,
        initial_training_sessions=int(cohort.split.eq("train").sum()),
        later_test_sessions=len(expected),
        known_players=len(searches),
        tuning_labels_before_earliest_outer_test=True,
        current_baseline_predictions_reproduced=True,
        failed_inner_fits=sum("error" in t for c in searches for t in c["trials"]),
        serving_models_changed=False,
        new_independent_validation=False,
    )
    global_choice = json.loads((OUT / "global-best-inner.json").read_text())
    (OUT / "metrics.json").write_text(
        json.dumps(
            dict(
                global_earlier_choice=global_choice,
                personal_earlier_choices={
                    c["participant"]: c["chosen"] for c in searches
                },
                continuous_metrics=metrics,
                comparisons=comparisons,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    pd.DataFrame(records).to_csv(OUT / "predictions.csv", index=False)
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2))
    lines = [
        "# Exhaustive integer Random Forest structure search",
        "",
        f"250 trees, seed42 and the same 26 measured motion features. Leaf sizes 1–{provenance['leaf_range'][1]}; maximum depths 1–{provenance['depth_range'][1]} and unlimited. Larger leaves force a root-only tree; larger depths cannot matter for the available training histories. Fractional leaf-size schedules and other forest settings are not part of this integer search.",
        "",
        f"{verification['raw_integer_grid_per_person']:,} integer pairs per player, {verification['raw_setting_person_evaluations']:,} setting/person evaluations. Exact structural equivalence reduces these to {verification['fitted_effective_setting_person_evaluations']:,} fitted setting/person evaluations, each with three expanding chronological folds and all 250 trees. No tree truncation or reduced-tree approximation is used.",
        "",
        f"All tuning records precede {common}, the earliest held-out football session for any player. Global selection gives each player equal influence; personal selection uses each player’s own earlier validation only. Tie-break: earlier MAE, RMSE, shallower depth, then larger leaf. Equivalence is asserted only on the earlier folds; tied settings can behave differently after histories grow. The chosen representative is fixed before later answers.",
        "",
        "The final test uses the identical 136 later sessions from five known players, starting with their 558 earlier training sessions. Predict each next complete session, reveal the genuine exertion answer, append it to that person’s history and refit. Hyperparameters are not reselected from held-out answers. Current baseline predictions reproduce the previous replay.",
        "",
        "## Earlier-data choice",
        "",
        f"One shared setting for every personal model: maximum depth **{global_choice['depth']}**, minimum leaf **{global_choice['leaf']}**. Earlier three-fold MAE: {global_choice['inner_mae']:.6f}.",
        "",
        "| Player | Earlier-selected depth | Earlier-selected leaf |",
        "|---|---:|---:|",
    ]
    for c in sorted(searches, key=lambda c: c["participant"]):
        lines.append(
            f"| {c['participant']} | {c['chosen']['depth']} | {c['chosen']['leaf']} |"
        )
    lines += [
        "",
        "## Later continuous-update test",
        "",
        "| Configuration policy | MAE /10 | RMSE /10 | Within one point |",
        "|---|---:|---:|---:|",
    ]
    for key, r in metrics.items():
        lines.append(
            f"| {key} | {r['mae_scale_points_0_10']:.6f} | {r['rmse_scale_points_0_10']:.6f} | {r['within_one_scale_point_fraction']:.1%} |"
        )
    lines += [
        "",
        "## Limits and files",
        "",
        "These are retrospective whole-session exertion results on five players, not live current-fatigue validation. The same historical test sessions have already been inspected; this is not fresh independent evidence. A wide tuning grid can overfit earlier validation too. Paired-person bootstrap intervals in metrics.json describe uncertainty conditional on the selected policy and do not correct for repeated searches or establish population-wide superiority. No serving model or measured-player database is changed.",
        "",
        "global-inner-grid.csv contains every integer pair’s equal-player earlier validation scores, including equivalent settings; blank depth means unlimited depth. inner-search-results.csv contains every actually fitted representative and its raw-setting multiplicity. search-checkpoints/ contains chronological folds, scores and genuine source IDs. replay-global/ and replay-personal/ contain every held-out prediction and forecast-time audit. metrics.json includes all per-player metrics, signed bias and severe underestimation.",
        "",
        "Reproduce: run scripts/search_forest_structure.py, then scripts/evaluate_forest_structure_search.py with the isolated benchmark environment and PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    versions = {
        name: metadata.version(name)
        for name in ["numpy", "pandas", "scikit-learn", "scipy"]
    }
    (OUT / "runtime-versions.json").write_text(json.dumps(versions, indent=2))
    (OUT / "requirements-search.txt").write_text(
        "\n".join(name + "==" + value for name, value in versions.items()) + "\n"
    )
    (OUT / "sha256sums.json").write_text(
        json.dumps(
            {
                str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in OUT.rglob("*")
                if p.is_file() and p.name != "sha256sums.json"
            },
            indent=2,
        )
    )
    print("SETTINGS " + json.dumps(global_choice), flush=True)
    print(
        "ERRORS "
        + json.dumps(
            {k: round(v["mae_scale_points_0_10"], 6) for k, v in metrics.items()}
        ),
        flush=True,
    )
    print(json.dumps(comparisons, indent=2), flush=True)
    print(json.dumps(verification, indent=2), flush=True)


if __name__ == "__main__":
    main()
