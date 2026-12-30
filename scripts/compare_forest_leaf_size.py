"""Isolate a requested leaf size versus leaf3 at fixed depth6 in continuous replay."""

import argparse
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
from benchmark_shared_personal import long_history, registry
from fatigue_dataset import read_package, score_frame
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/random-forest-leaf-ablation"
TRACK = "soccermon_session_rpe"


def leaf_registry(leaf):
    models = registry()
    models[f"depth6_leaf{leaf}"] = [
        RandomForestRegressor(
            n_estimators=250,
            max_depth=6,
            min_samples_leaf=leaf,
            random_state=42,
            n_jobs=1,
        )
    ]
    return models


def job(plan, person, data, spec, fingerprint, output, leaf):
    replay.OUT = Path(output)
    replay.registry = lambda: leaf_registry(leaf)
    return replay.replay_person(plan, person, data, spec, fingerprint)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leaf", type=int, default=5)
    args = parser.parse_args()
    leaf = args.leaf
    if leaf < 1:
        parser.error("--leaf must be positive")
    if leaf != 5:
        OUT = ROOT / f"reports/random-forest-leaf-{leaf}-ablation"
    candidate = f"depth6_leaf{leaf}"
    data, schema = read_package(DEFAULT_DATA)
    cohort = long_history(data, TRACK)
    spec = schema["tracks"][TRACK]
    plan = dict(
        track=TRACK,
        profile="motion",
        mode="personal",
        family=candidate,
        config_by_person={
            p: dict(config=0, parameter=None) for p in cohort.participant_id.unique()
        },
    )
    fingerprint = hashlib.sha256(
        Path(__file__).read_bytes()
        + Path(replay.__file__).read_bytes()
        + (Path(DEFAULT_DATA) / "observations.csv").read_bytes()
        + str(leaf).encode()
    ).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [
            pool.submit(job, plan, person, data, spec, fingerprint, str(OUT), leaf)
            for _, person in cohort.groupby("participant_id")
        ]
        for task in as_completed(jobs):
            print(task.result(), flush=True)
    files = list((OUT / "continuous-checkpoints" / TRACK / "motion").glob("*.json"))
    checkpoints = [json.loads(p.read_text()) for p in files]
    assert len(checkpoints) == cohort.participant_id.nunique()
    indexed = cohort.set_index("sample_id", drop=False)
    expected = set(cohort.loc[cohort.split.eq("test"), "sample_id"])
    scores = {}
    records = []
    for method, label in [
        ("personal_current_rf", "depth6_leaf3"),
        ("earlier_inner_selected", candidate),
    ]:
        rows = [
            r for c in checkpoints for r in c["predictions"] if r["method"] == method
        ]
        assert len(rows) == len(expected) and {r["sample_id"] for r in rows} == expected
        scores[label] = score_frame(
            indexed.loc[[r["sample_id"] for r in rows]],
            [r["prediction_native"] for r in rows],
            spec,
        )
        records.extend(dict(configuration=label, **r) for r in rows)
    # Verify the rerun baseline exactly matches the previously recorded forecasts.
    prior = pd.read_csv(
        PREVIOUS / "continuous-predictions.csv", float_precision="round_trip"
    )
    prior = prior.loc[
        prior.track.eq(TRACK) & prior.method.eq("personal_current_rf")
    ].set_index("sample_id")
    current = {
        r["sample_id"]: r["prediction_native"]
        for r in records
        if r["configuration"] == "depth6_leaf3"
    }
    for identity, prediction in current.items():
        assert np.isclose(
            prediction, prior.loc[identity, "prediction_native"], rtol=0, atol=1e-12
        )
    original = json.load(open(PREVIOUS / "continuous-metrics.json"))
    tuned = next(
        s
        for s in original
        if s["track"] == TRACK and s["method"] == "earlier_inner_selected"
    )
    if leaf != 5:
        prior_leaf5 = ROOT / "reports/random-forest-leaf-ablation/metrics.json"
        if prior_leaf5.exists():
            scores["depth6_leaf5_previous"] = json.loads(prior_leaf5.read_text())[
                "configurations"
            ]["depth6_leaf5"]
    scores["depth3_leaf5_previous"] = tuned
    a = {
        p["participant_id"]: p["mae_scale_points_0_10"]
        for p in scores["depth6_leaf3"]["per_person"]
    }
    b = {
        p["participant_id"]: p["mae_scale_points_0_10"]
        for p in scores[candidate]["per_person"]
    }
    differences = np.array([b[p] - a[p] for p in sorted(a)])
    rng = np.random.default_rng(42)
    interval = np.quantile(
        rng.choice(differences, size=(10000, len(differences)), replace=True).mean(
            axis=1
        ),
        [0.025, 0.975],
    ).tolist()
    comparison = dict(
        candidate_leaf_size=leaf,
        mean_mae_difference_candidate_minus_leaf3=float(differences.mean()),
        paired_person_bootstrap_95_interval=interval,
        people_improved=int((differences < 0).sum()),
        people_worsened=int((differences > 0).sum()),
        people_tied=int((differences == 0).sum()),
        percent_mae_reduction=100
        * (
            scores["depth6_leaf3"]["mae_scale_points_0_10"]
            - scores[candidate]["mae_scale_points_0_10"]
        )
        / scores["depth6_leaf3"]["mae_scale_points_0_10"],
    )
    (OUT / "metrics.json").write_text(
        json.dumps(
            dict(configurations=scores, comparison=comparison),
            indent=2,
            allow_nan=False,
        )
    )
    pd.DataFrame(records).to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(
        [
            dict(
                participant=p,
                current_mae=a[p],
                candidate_mae=b[p],
                difference=b[p] - a[p],
            )
            for p in sorted(a)
        ]
    ).to_csv(OUT / "per-player.csv", index=False)
    versions = {p: metadata.version(p) for p in ["scikit-learn", "numpy", "pandas"]}
    (OUT / "provenance.json").write_text(
        json.dumps(
            dict(
                fingerprint=fingerprint,
                versions=versions,
                track=TRACK,
                trees=250,
                seed=42,
                inputs=spec["feature_profiles"]["motion"],
                cohort_people=len(a),
                initial_training_reports=int(cohort.split.eq("train").sum()),
                later_test_reports=len(expected),
                baseline_predictions_reproduced=True,
                protocol=f"same known-person predict–reveal–retrain schedule, exact initial training prefixes and all 136 later sessions; leaf size only changes from3 to{leaf} at fixed depth6",
                new_independent_validation=False,
                serving_models_changed=False,
            ),
            indent=2,
        )
    )
    lines = [
        "# Random Forest leaf-size comparison",
        "",
        f"One setting changes: minimum observations per leaf, 3 → {leaf}. Both use 250 trees, maximum depth6, seed42 and identical motion inputs. Five known football players; 558 initial training sessions and 136 later test sessions. Predict each session before revealing its genuine exertion answer, then refit on accumulated personal history. The baseline forecasts reproduce the previous replay.",
        "",
        "| Configuration | MAE /10 | RMSE /10 | Within one point |",
        "|---|---:|---:|---:|",
    ]
    for label, s in scores.items():
        lines.append(
            f"| {label} | {s['mae_scale_points_0_10']:.6f} | {s['rmse_scale_points_0_10']:.6f} | {s['within_one_scale_point_fraction']:.1%} |"
        )
    lines += [
        "",
        f"Leaf{leaf} minus leaf3 MAE: {differences.mean():.6f}; {comparison['people_improved']}/5 players improve and {comparison['people_worsened']}/5 worsen. Paired-person bootstrap interval: {interval}. This interval does not correct for repeated inspection or estimate prospective population performance.",
        "",
        "The depth3/leaf5 row is the previous tuned configuration, shown for context; it changes depth too. This is exploratory reuse of already inspected whole-session exertion data. It does not validate live fatigue or justify serving promotion. No live model or measured-player database is modified.",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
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
        json.dumps(
            {k: round(v["mae_scale_points_0_10"], 6) for k, v in scores.items()}
        ),
        flush=True,
    )
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    main()
