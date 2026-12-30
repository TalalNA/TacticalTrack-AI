"""Known-person live-update Linear SVR versus tuned depth2/leaf8 forest.

Tune on exactly the RF search's three chronological folds before its common
cutoff. Evaluate the same 136 later sessions with predict–reveal–refit. Also
replay the exact earlier fixed-model SVR winner settings as requested context.
"""

import hashlib
import importlib.metadata as metadata
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import replay_long_history as replay
from benchmark_fatigue_suite import DEFAULT_DATA, predict
from benchmark_fatigue_suite import registry as old_registry
from benchmark_shared_personal import long_history
from fatigue_dataset import read_package, score_frame
from search_forest_structure import OUT as RF_SEARCH
from search_forest_structure import TRACK, forest
from sklearn.dummy import DummyRegressor
from sklearn.svm import LinearSVR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/linear-svr-live-vs-tuned-forest"


def candidates():
    return [
        dict(
            C=c,
            epsilon=e,
            loss=loss,
            dual="auto",
            max_iter=50000,
            tol=1e-5,
            random_state=42,
        )
        for c in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
        for e in [0.0, 0.05, 0.1, 0.2, 0.5]
        for loss in ["epsilon_insensitive", "squared_epsilon_insensitive"]
    ]


def search_person(person, data, spec, columns, configs, fingerprint):
    identity = person.participant_id.iloc[0]
    dest = OUT / "search-checkpoints" / f"{identity.replace('/', '_')}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and json.loads(dest.read_text()).get("fingerprint") == fingerprint:
        return f"RESUMED search {identity}"
    rf = json.loads((RF_SEARCH / "search-checkpoints" / dest.name).read_text())
    indexed = data.set_index("sample_id", drop=False)
    trials = []
    start = time.monotonic()
    for index, parameters in enumerate(configs):
        frames = []
        predictions = []
        warnings = []
        try:
            for fold in rf["inner_folds"]:
                training = indexed.loc[fold["training_ids"]]
                validation = indexed.loc[fold["validation_ids"]]
                assert (
                    training.participant_id.eq(identity).all()
                    and validation.participant_id.eq(identity).all()
                )
                assert (
                    training.session_order_end.max()
                    < validation.session_order_start.min()
                )
                assert validation.report_order.max() < rf["common_tuning_cutoff"]
                p, info = predict(
                    LinearSVR(**parameters), training, validation, columns, spec
                )
                frames.append(validation)
                predictions.extend(p.tolist())
                warnings.extend(info.get("warnings", []))
            s = score_frame(pd.concat(frames, ignore_index=True), predictions, spec)
            trials.append(
                dict(
                    config=index,
                    parameters=parameters,
                    inner_mae=s["mae_scale_points_0_10"],
                    inner_rmse=s["rmse_scale_points_0_10"],
                    warnings=sorted(set(warnings)),
                )
            )
        except Exception as e:
            trials.append(
                dict(
                    config=index,
                    parameters=parameters,
                    error=type(e).__name__ + ": " + str(e),
                )
            )
    chosen = min(
        [t for t in trials if "error" not in t],
        key=lambda t: (t["inner_mae"], t["inner_rmse"], t["config"]),
    )
    payload = dict(
        fingerprint=fingerprint,
        participant=identity,
        chosen=chosen,
        trials=trials,
        folds=rf["inner_folds"],
        common_cutoff=rf["common_tuning_cutoff"],
        seconds=time.monotonic() - start,
    )
    dest.write_text(json.dumps(payload, indent=2, allow_nan=False))
    return f"DONE search {identity}: {chosen['parameters']}, inner MAE={chosen['inner_mae']:.5f}; {payload['seconds']:.1f}s"


def replay_job(variant, plan, person, data, spec, fingerprint):
    identity = person.participant_id.iloc[0]
    parameters = plan["config_by_person"][identity]["svr_parameters"]
    replay.OUT = OUT / f"replay-{variant}"
    # The helper's internal reference slot is deliberately the tuned 2/8 RF;
    # public output labels identify it as tuned_rf_depth2_leaf8, not current RF.
    replay.registry = lambda: {
        "linear_svr_candidate": [LinearSVR(**parameters)],
        "random_forest_current": [forest(2, 8)],
        "mean": [DummyRegressor()],
    }
    return replay.replay_person(plan, person, data, spec, fingerprint)


def main():
    data, schema = read_package(DEFAULT_DATA)
    cohort = long_history(data, TRACK)
    spec = schema["tracks"][TRACK]
    columns = spec["feature_profiles"]["motion"]
    configs = candidates()
    OUT.mkdir(parents=True, exist_ok=True)
    rf_provenance = json.loads((RF_SEARCH / "provenance.json").read_text())
    fingerprint = hashlib.sha256(
        Path(__file__).read_bytes()
        + Path(replay.__file__).read_bytes()
        + Path(__file__).with_name("benchmark_fatigue_suite.py").read_bytes()
        + (Path(DEFAULT_DATA) / "observations.csv").read_bytes()
        + json.dumps(configs, sort_keys=True).encode()
    ).hexdigest()
    (OUT / "provenance.json").write_text(
        json.dumps(
            dict(
                fingerprint=fingerprint,
                common_cutoff=rf_provenance["common_tuning_cutoff"],
                configs=configs,
                inputs=columns,
                initial_training_sessions=int(cohort.split.eq("train").sum()),
                later_test_sessions=int(cohort.split.eq("test").sum()),
                players=cohort.participant_id.nunique(),
                protocol="same earlier three time folds as tuned RF; global SVR parameters selected by equal-person earlier MAE; later 136 sessions predict first, reveal genuine answer and refit before next; same inputs and growing personal history",
                reference_rf=dict(trees=250, max_depth=2, min_samples_leaf=8, seed=42),
                new_independent_validation=False,
                serving_models_changed=False,
            ),
            indent=2,
        )
    )
    with ProcessPoolExecutor(
        max_workers=5, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [
            pool.submit(
                search_person, person, data, spec, columns, configs, fingerprint
            )
            for _, person in cohort.groupby("participant_id")
        ]
        for job in as_completed(jobs):
            print(job.result(), flush=True)
    searches = [
        json.loads(p.read_text()) for p in (OUT / "search-checkpoints").glob("*.json")
    ]
    assert len(searches) == cohort.participant_id.nunique() and all(
        c["fingerprint"] == fingerprint for c in searches
    )
    global_trials = []
    for index, parameters in enumerate(configs):
        trials = [c["trials"][index] for c in searches]
        if any("error" in t for t in trials):
            continue
        global_trials.append(
            dict(
                config=index,
                parameters=parameters,
                inner_mae=float(np.mean([t["inner_mae"] for t in trials])),
                inner_rmse=float(
                    np.sqrt(np.mean([t["inner_rmse"] ** 2 for t in trials]))
                ),
            )
        )
    best = min(
        global_trials, key=lambda t: (t["inner_mae"], t["inner_rmse"], t["config"])
    )
    pd.DataFrame(
        [
            dict(
                config=t["config"],
                **t["parameters"],
                inner_mae=t["inner_mae"],
                inner_rmse=t["inner_rmse"],
            )
            for t in global_trials
        ]
    ).to_csv(OUT / "svr-inner-grid.csv", index=False)
    plans = {}
    for variant in ["global_tuned", "personal_tuned", "original_winner"]:
        choices = {}
        for c in searches:
            identity = c["participant"]
            if variant == "global_tuned":
                parameters = best["parameters"]
            elif variant == "personal_tuned":
                parameters = c["chosen"]["parameters"]
            else:
                old = json.loads(
                    (
                        ROOT
                        / "reports/fatigue-suite-expanded-model-comparison/checkpoints"
                        / TRACK
                        / "motion"
                        / f"{identity.replace('/', '_')}.json"
                    ).read_text()
                )
                template = old_registry()["linear_svr"][
                    old["results"]["linear_svr"]["chosen_config"]
                ]
                parameters = template.get_params(deep=False)
            choices[identity] = dict(
                config=0, parameter=None, svr_parameters=parameters
            )
        plans[variant] = dict(
            track=TRACK,
            profile="motion",
            mode="personal",
            family="linear_svr_candidate",
            config_by_person=choices,
        )
    (OUT / "replay-plans.json").write_text(json.dumps(plans, indent=2))
    print("GLOBAL TUNED SVR " + json.dumps(best), flush=True)
    with ProcessPoolExecutor(
        max_workers=5, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [
            pool.submit(replay_job, variant, plan, person, data, spec, fingerprint)
            for variant, plan in plans.items()
            for _, person in cohort.groupby("participant_id")
        ]
        for job in as_completed(jobs):
            print(job.result(), flush=True)
    indexed = cohort.set_index("sample_id", drop=False)
    expected = set(cohort.loc[cohort.split.eq("test"), "sample_id"])
    rf_reference = pd.read_csv(
        RF_SEARCH / "predictions.csv", float_precision="round_trip"
    )
    rf_reference = rf_reference.loc[
        rf_reference.configuration.eq("global_three_fold_selected")
    ].set_index("sample_id")
    metrics = {}
    records = []
    warnings = {}
    for variant, plan in plans.items():
        checkpoints = [
            json.loads(p.read_text())
            for p in (
                OUT / f"replay-{variant}" / "continuous-checkpoints" / TRACK / "motion"
            ).glob("*.json")
        ]
        assert {c["participant"] for c in checkpoints} == set(cohort.participant_id)
        for c in checkpoints:
            assert c["selection"] == plan and c["fingerprint"] == fingerprint
            assert all(a["own_latest_end"] < a["cutoff"] for a in c["audit"])
        for method, label in [
            ("earlier_inner_selected", f"linear_svr_{variant}"),
            ("personal_current_rf", "tuned_rf_depth2_leaf8"),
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
                        rf_reference.loc[r["sample_id"], "prediction_native"],
                        rtol=0,
                        atol=1e-12,
                    )
                if label in metrics:
                    continue
            s = score_frame(
                indexed.loc[[r["sample_id"] for r in rows]],
                [r["prediction_native"] for r in rows],
                spec,
            )
            metrics[label] = s
            records.extend(dict(configuration=label, **r) for r in rows)
            warnings[label] = sum(
                bool(a.get("warnings"))
                for c in checkpoints
                for a in c["audit"]
                if a["method"] == method
            )
    baseline = metrics["tuned_rf_depth2_leaf8"]
    base = {
        p["participant_id"]: p["mae_scale_points_0_10"] for p in baseline["per_person"]
    }
    rng = np.random.default_rng(42)
    contrasts = {}
    for variant in plans:
        label = f"linear_svr_{variant}"
        score = metrics[label]
        own = {
            p["participant_id"]: p["mae_scale_points_0_10"] for p in score["per_person"]
        }
        diff = np.array([own[p] - base[p] for p in sorted(base)])
        contrasts[label] = dict(
            mae_difference_svr_minus_rf=float(diff.mean()),
            percent_mae_reduction=100
            * (baseline["mae_scale_points_0_10"] - score["mae_scale_points_0_10"])
            / baseline["mae_scale_points_0_10"],
            people_better=int((diff < 0).sum()),
            people_worse=int((diff > 0).sum()),
            paired_person_bootstrap_95_interval=np.quantile(
                rng.choice(diff, size=(10000, len(diff)), replace=True).mean(axis=1),
                [0.025, 0.975],
            ).tolist(),
        )
    (OUT / "metrics.json").write_text(
        json.dumps(
            dict(
                global_earlier_choice=best,
                continuous_metrics=metrics,
                contrasts=contrasts,
                forecast_fits_with_warnings=warnings,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    pd.DataFrame(records).to_csv(OUT / "predictions.csv", index=False)
    per = []
    for label, s in metrics.items():
        per.extend(dict(configuration=label, **p) for p in s["per_person"])
    pd.DataFrame(per).to_csv(OUT / "per-player.csv", index=False)
    checks = dict(
        players=len(searches),
        initial_training_sessions=int(cohort.split.eq("train").sum()),
        later_test_sessions=len(expected),
        svr_configs=len(configs),
        chronological_inner_folds=3,
        global_tuning_before_first_outer_test=True,
        tuned_rf_predictions_exactly_reproduced_in_all_three_replays=True,
        failed_inner_fits=sum("error" in t for c in searches for t in c["trials"]),
        new_independent_validation=False,
        serving_models_changed=False,
    )
    (OUT / "verification.json").write_text(json.dumps(checks, indent=2))
    lines = [
        "# Linear SVR versus tuned Random Forest: continuous updates",
        "",
        "Five known football players, 558 initial training sessions and the identical 136 later test sessions. Each model predicts a complete session before revealing its genuine exertion answer, then refits on the growing personal history. All models use the same 26 motion features, training-only imputation/scaling and equal-session/person scoring. This is batch retraining after each answer, not native incremental partial_fit.",
        "",
        "The reference forest has 250 trees, depth2, minimum leaf8 and seed42. Its forecasts are reproduced exactly in all three new replays. SVR is LinearSVR, the regression form of a linear SVM. A 90-configuration grid searches C, epsilon and loss using exactly the forest search’s three expanding earlier folds, all before the common cutoff "
        + rf_provenance["common_tuning_cutoff"]
        + ". No later test answer chooses SVR parameters.",
        "",
        "Three SVR policies are reported separately: one globally earlier-selected parameter set; per-player earlier-selected parameters; and the exact per-player settings of the original fixed-model winner (now refitted after every genuine answer). The original-winner policy retains its original earlier tuning protocol, so it is contextual rather than a newly matched three-fold selection.",
        "",
        "Global earlier-selected SVR settings: " + json.dumps(best["parameters"]) + ".",
        "",
        "| Continuous-update policy | MAE /10 | RMSE /10 | Within one point | Bias | High-report underestimate >1 | Forecast fits with warnings |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, s in metrics.items():
        high = s["high_report_underestimated_over_one_scale_point_fraction"]
        ht = "—" if high is None else f"{high:.1%}"
        lines.append(
            f"| {label} | {s['mae_scale_points_0_10']:.6f} | {s['rmse_scale_points_0_10']:.6f} | {s['within_one_scale_point_fraction']:.1%} | {s['bias_scale_points_0_10']:.6f} | {ht} | {warnings[label]} |"
        )
    lines += [
        "",
        "## Scope and evidence",
        "",
        "The primary matched comparison is globally three-fold-tuned SVR versus globally three-fold-tuned RF. Per-player SVR tuning is a separate prespecified policy. These are reused retrospective whole-session exertion outcomes, not fresh prospective or live current-fatigue validation. Only five people contribute independent player-level evidence; paired-person bootstrap intervals do not correct for repeated exploration. No serving model or measured-player store is modified.",
        "",
        "metrics.json and per-player.csv contain per-person scores and all contrasts. svr-inner-grid.csv contains earlier validation scores for every configuration. search-checkpoints/ retains the exact earlier folds, warnings and trials. replay-*/ contains all forecast-time histories and predictions. predictions.csv has complete later-session coverage.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    versions = {
        name: metadata.version(name)
        for name in ["numpy", "pandas", "scikit-learn", "scipy"]
    }
    (OUT / "runtime-versions.json").write_text(json.dumps(versions, indent=2))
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
    print(
        "LIVE ERRORS "
        + json.dumps(
            {k: round(s["mae_scale_points_0_10"], 6) for k, s in metrics.items()}
        ),
        flush=True,
    )
    print("CONTRASTS " + json.dumps(contrasts), flush=True)
    print("WARNINGS " + json.dumps(warnings), flush=True)


if __name__ == "__main__":
    main()
