"""Exhaustive finite integer RF structure search using three earlier time folds.

At most n-1 depth can matter for n training rows, and leaf>n/2 forces a
stump. Bootstrap trees use no more than M distinct training rows; with minimum
leaf L, maximum possible depth is floor(M/L)-1. This gives exact equivalence
classes on the inner folds, without approximating or truncating fitted trees.
The final 20% of each person's sessions never chooses hyperparameters.
"""

import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_fatigue_suite import DEFAULT_DATA, predict
from benchmark_shared_personal import long_history, ordered
from fatigue_dataset import read_package, score_frame
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/random-forest-exhaustive-structure"
TRACK = "soccermon_session_rpe"


def forest(depth, leaf):
    return RandomForestRegressor(
        n_estimators=250,
        max_depth=depth,
        min_samples_leaf=leaf,
        random_state=42,
        n_jobs=1,
    )


def bootstrap_max_unique(n):
    probe = forest(1, 1).fit(np.zeros((n, 1)), np.arange(n, dtype=float))
    return max(len(np.unique(indices)) for indices in probe.estimators_samples_)


def canonical(depth, leaf, max_unique, leaf_limit):
    if 2 * leaf > max_unique:
        return (1, leaf_limit)
    bound = max_unique // leaf - 1
    return (min(depth if depth is not None else bound, bound), leaf)


def candidate_groups(max_unique, leaf_limit, depth_limit):
    groups = {}
    for leaf in range(1, leaf_limit + 1):
        for depth in [*range(1, depth_limit + 1), None]:
            rep = canonical(depth, leaf, max_unique, leaf_limit)
            groups.setdefault(rep, 0)
            groups[rep] += 1
    return groups


def search_person(
    person, spec, columns, leaf_limit, depth_limit, fingerprint, common_cutoff
):
    identity = person.participant_id.iloc[0]
    dest = OUT / "search-checkpoints" / f"{identity.replace('/', '_')}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and json.loads(dest.read_text()).get("fingerprint") == fingerprint:
        return f"RESUMED {identity}"
    outer_training = ordered(person.loc[person.split.eq("train")])
    training = outer_training.loc[
        (outer_training.session_order_end < common_cutoff)
        & (outer_training.report_order < common_cutoff)
    ]
    start = time.monotonic()
    # One row per independent football session: no pseudo-repeated windows.
    assert training.session_id.is_unique and np.all(training.session_weight == 1)
    folds = list(TimeSeriesSplit(n_splits=3).split(training))
    prepared = []
    for ti, vi in folds:
        cal = training.iloc[ti]
        validation = training.iloc[vi]
        assert cal.session_order_end.max() < validation.session_order_start.min()
        prepared.append((cal, validation, bootstrap_max_unique(len(cal))))
    max_unique = max(m for _, _, m in prepared)
    groups = candidate_groups(max_unique, leaf_limit, depth_limit)
    trials = []
    for index, ((depth, leaf), multiplicity) in enumerate(sorted(groups.items()), 1):
        predictions = []
        frames = []
        warnings = []
        try:
            for cal, validation, _ in prepared:
                p, info = predict(forest(depth, leaf), cal, validation, columns, spec)
                frames.append(validation)
                predictions.extend(p.tolist())
                warnings.extend(info.get("warnings", []))
            metric = score_frame(
                pd.concat(frames, ignore_index=True), predictions, spec
            )
            trials.append(
                dict(
                    depth=depth,
                    leaf=leaf,
                    equivalent_integer_settings=multiplicity,
                    inner_mae=metric["mae_scale_points_0_10"],
                    inner_rmse=metric["rmse_scale_points_0_10"],
                    warnings=sorted(set(warnings)),
                )
            )
        except Exception as e:
            trials.append(
                dict(
                    depth=depth,
                    leaf=leaf,
                    equivalent_integer_settings=multiplicity,
                    error=type(e).__name__ + ": " + str(e),
                )
            )
        if index % 50 == 0:
            print(
                f"PROGRESS {identity} {index}/{len(groups)} effective configurations",
                flush=True,
            )
    valid = [t for t in trials if "error" not in t]
    chosen = min(
        valid, key=lambda t: (t["inner_mae"], t["inner_rmse"], t["depth"], -t["leaf"])
    )
    inner_frame = pd.concat([v for _, v, _ in prepared], ignore_index=True)
    verification_predictions = []
    for cal, validation, _ in prepared:
        p, _ = predict(
            forest(chosen["depth"], chosen["leaf"]), cal, validation, columns, spec
        )
        verification_predictions.extend(p.tolist())
    payload = dict(
        fingerprint=fingerprint,
        participant=identity,
        chosen=chosen,
        trials=trials,
        raw_integer_settings=(depth_limit + 1) * leaf_limit,
        effective_settings=len(groups),
        maximum_bootstrap_distinct_rows=max_unique,
        common_tuning_cutoff=common_cutoff,
        tuning_ids=training.sample_id.tolist(),
        outer_training_ids=outer_training.sample_id.tolist(),
        inner_folds=[
            dict(
                training_ids=a.sample_id.tolist(),
                validation_ids=b.sample_id.tolist(),
                bootstrap_distinct_upper_bound=m,
            )
            for a, b, m in prepared
        ],
        chosen_validation_ids=inner_frame.sample_id.tolist(),
        chosen_validation_predictions=verification_predictions,
        seconds=time.monotonic() - start,
    )
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    temp.replace(dest)
    return f"DONE {identity}: depth={chosen['depth']} leaf={chosen['leaf']}, earlier MAE={chosen['inner_mae']:.4f}; {len(groups)} effective / {payload['raw_integer_settings']} integer settings; {payload['seconds']:.1f}s"


def main():
    data, schema = read_package(DEFAULT_DATA)
    cohort = long_history(data, TRACK)
    spec = schema["tracks"][TRACK]
    columns = spec["feature_profiles"]["motion"]
    # Bounds use record counts only, not held-out answers. Training stops before
    # the final session, so these bounds also cover all outer replay histories.
    common_cutoff = cohort.loc[cohort.split.eq("test"), "session_order_start"].min()
    largest_person = cohort.groupby("participant_id").size().max()
    leaf_limit = int(largest_person // 2 + 1)
    depth_limit = int(largest_person - 1)
    fingerprint = hashlib.sha256(
        Path(__file__).read_bytes()
        + (Path(DEFAULT_DATA) / "observations.csv").read_bytes()
        + Path(__file__).with_name("benchmark_fatigue_suite.py").read_bytes()
    ).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    provenance = dict(
        fingerprint=fingerprint,
        track=TRACK,
        trees=250,
        seed=42,
        leaf_range=[1, leaf_limit],
        depth_range=[1, depth_limit],
        also_unlimited_depth=True,
        raw_grid_per_person=leaf_limit * (depth_limit + 1),
        cohort_people=cohort.participant_id.nunique(),
        cohort_sessions=len(cohort),
        initial_training_sessions=int(cohort.split.eq("train").sum()),
        later_test_sessions=int(cohort.split.eq("test").sum()),
        common_tuning_cutoff=common_cutoff,
        protocol="three expanding chronological inner folds before earliest outer-test date across all players; own earlier sessions only; tune before outer; then fixed choices in predict–reveal–retrain replay",
        tie_break="minimum inner session-weighted MAE, then RMSE, then shallower depth, then larger leaf",
        equivalence="For each bootstrap tree with at most M distinct rows and minimum leaf L, depth cannot exceed floor(M/L)-1. Leaf sizes above M/2 force a root-only tree. Group settings only where every inner fold is provably equivalent. Continuous outer outcomes of unselected settings are not searched.",
        not_covered="Fractional leaf-size schedules, other tree counts/seeds/feature sampling or other RF hyperparameters; this search covers fixed integer depth and leaf sizes for this finite observed cohort.",
        new_independent_validation=False,
        serving_models_changed=False,
    )
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2))
    with ProcessPoolExecutor(
        max_workers=5, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [
            pool.submit(
                search_person,
                person,
                spec,
                columns,
                leaf_limit,
                depth_limit,
                fingerprint,
                common_cutoff,
            )
            for _, person in cohort.groupby("participant_id")
        ]
        for job in as_completed(jobs):
            print(job.result(), flush=True)
    checkpoints = [
        json.loads(p.read_text()) for p in (OUT / "search-checkpoints").glob("*.json")
    ]
    assert len(checkpoints) == cohort.participant_id.nunique()
    for c in checkpoints:
        assert c["fingerprint"] == fingerprint
    plan = dict(
        track=TRACK,
        profile="motion",
        mode="personal",
        family="exhaustive_rf",
        config_by_person={
            c["participant"]: dict(
                config=0,
                parameter=None,
                depth=c["chosen"]["depth"],
                leaf=c["chosen"]["leaf"],
            )
            for c in checkpoints
        },
    )
    (OUT / "replay-plan.json").write_text(json.dumps(plan, indent=2))
    pd.DataFrame(
        [
            dict(participant=c["participant"], **t)
            for c in checkpoints
            for t in c["trials"]
        ]
    ).to_csv(OUT / "inner-search-results.csv", index=False)
    lookup = {
        c["participant"]: {
            (t["depth"], t["leaf"]): t for t in c["trials"] if "error" not in t
        }
        for c in checkpoints
    }
    global_trials = []
    for leaf in range(1, leaf_limit + 1):
        for depth in [*range(1, depth_limit + 1), None]:
            scores = []
            for c in checkpoints:
                rep = canonical(
                    depth, leaf, c["maximum_bootstrap_distinct_rows"], leaf_limit
                )
                scores.append(lookup[c["participant"]][rep])
            global_trials.append(
                dict(
                    depth=depth,
                    leaf=leaf,
                    inner_mae=float(np.mean([r["inner_mae"] for r in scores])),
                    inner_rmse=float(
                        np.sqrt(np.mean([r["inner_rmse"] ** 2 for r in scores]))
                    ),
                )
            )
    best = min(
        global_trials,
        key=lambda t: (
            t["inner_mae"],
            t["inner_rmse"],
            t["depth"] if t["depth"] is not None else depth_limit + 1,
            -t["leaf"],
        ),
    )
    global_plan = dict(
        track=TRACK,
        profile="motion",
        mode="personal",
        family="exhaustive_rf",
        config_by_person={
            c["participant"]: dict(
                config=0, parameter=None, depth=best["depth"], leaf=best["leaf"]
            )
            for c in checkpoints
        },
    )
    (OUT / "global-replay-plan.json").write_text(json.dumps(global_plan, indent=2))
    (OUT / "global-best-inner.json").write_text(json.dumps(best, indent=2))
    pd.DataFrame(global_trials).to_csv(OUT / "global-inner-grid.csv", index=False)
    print("GLOBAL EARLIER-SELECTED SETTINGS: " + json.dumps(best), flush=True)
    print("SEARCH COMPLETE; global and personal replay plans saved.", flush=True)


if __name__ == "__main__":
    main()
