"""Sensitivity test: ten chronological segments from five genuine football players.

Never treat segments as ten independently recruited people. Every genuine
session is retained exactly once with its original participant ID and target.
Primary models reset at each half; matched full-history controls use all of
that real person's earlier answers on identical test sessions. Tune only on
three expanding folds inside each segment's first80%; predict before reveal.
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
from compare_linear_svr_live import candidates as svr_candidates
from fatigue_dataset import read_package, score_frame
from search_forest_structure import bootstrap_max_unique, candidate_groups, forest
from sklearn.model_selection import TimeSeriesSplit
from sklearn.svm import LinearSVR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/five-players-ten-segments"
TRACK = "soccermon_session_rpe"


def split_people(cohort):
    pieces = []
    for person, group in cohort.groupby("participant_id"):
        group = ordered(group)
        assert group.session_id.is_unique
        midpoint = len(group) // 2
        for half, local in enumerate([group.iloc[:midpoint], group.iloc[midpoint:]], 1):
            local = local.copy()
            local["original_participant_id"] = person
            local["segment_id"] = f"{person}::half{half}"
            local["segment_half"] = half
            boundary = int(np.ceil(0.8 * len(local)))
            local["segment_split"] = ["train"] * boundary + ["test"] * (
                len(local) - boundary
            )
            pieces.append(local)
    result = pd.concat(pieces, ignore_index=True)
    assert len(result) == len(cohort) and result.sample_id.is_unique
    assert result.participant_id.nunique() == 5 and result.segment_id.nunique() == 10
    return result


def tune_and_replay(
    segment, original, spec, columns, leaf_limit, depth_limit, fingerprint
):
    identity = segment.segment_id.iloc[0]
    person = segment.participant_id.iloc[0]
    dest = OUT / "checkpoints" / f"{identity.replace('/', '_')}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and json.loads(dest.read_text()).get("fingerprint") == fingerprint:
        return f"RESUMED {identity}"
    start = time.monotonic()
    training = ordered(segment.loc[segment.segment_split.eq("train")])
    test = ordered(segment.loc[segment.segment_split.eq("test")])
    folds = []
    for ti, vi in TimeSeriesSplit(n_splits=3).split(training):
        cal, validation = training.iloc[ti], training.iloc[vi]
        assert cal.session_order_end.max() < validation.session_order_start.min()
        assert validation.session_order_end.max() < test.session_order_start.min()
        folds.append((cal, validation, bootstrap_max_unique(len(cal))))
    groups = candidate_groups(max(n for _, _, n in folds), leaf_limit, depth_limit)
    rf_trials = []
    svr_trials = []
    for (depth, leaf), multiplicity in sorted(groups.items()):
        p = []
        v = []
        warnings = []
        for cal, validation, _ in folds:
            prediction, info = predict(
                forest(depth, leaf), cal, validation, columns, spec
            )
            p.extend(prediction.tolist())
            v.append(validation)
            warnings.extend(info.get("warnings", []))
        score = score_frame(pd.concat(v, ignore_index=True), p, spec)
        rf_trials.append(
            dict(
                depth=depth,
                leaf=leaf,
                raw_equivalent_settings=multiplicity,
                mae=score["mae_scale_points_0_10"],
                rmse=score["rmse_scale_points_0_10"],
                warnings=sorted(set(warnings)),
            )
        )
    rf_best = min(
        rf_trials, key=lambda x: (x["mae"], x["rmse"], x["depth"], -x["leaf"])
    )
    for index, parameters in enumerate(svr_candidates()):
        p = []
        v = []
        warnings = []
        try:
            for cal, validation, _ in folds:
                prediction, info = predict(
                    LinearSVR(**parameters), cal, validation, columns, spec
                )
                p.extend(prediction.tolist())
                v.append(validation)
                warnings.extend(info.get("warnings", []))
            score = score_frame(pd.concat(v, ignore_index=True), p, spec)
            svr_trials.append(
                dict(
                    config=index,
                    parameters=parameters,
                    mae=score["mae_scale_points_0_10"],
                    rmse=score["rmse_scale_points_0_10"],
                    warnings=sorted(set(warnings)),
                )
            )
        except Exception as e:
            svr_trials.append(
                dict(
                    config=index,
                    parameters=parameters,
                    error=type(e).__name__ + ": " + str(e),
                )
            )
    svr_best = min(
        [x for x in svr_trials if "error" not in x],
        key=lambda x: (x["mae"], x["rmse"], x["config"]),
    )
    models = {
        "rf_segment_tuned": forest(rf_best["depth"], rf_best["leaf"]),
        "linear_svr_segment_tuned": LinearSVR(**svr_best["parameters"]),
        "rf_current_depth6_leaf3": forest(6, 3),
    }
    own = training.copy()
    original = ordered(original)
    predictions = []
    audits = []
    for _, truth in test.groupby("session_id", sort=False):
        query = truth.copy()
        query["target_native"] = np.nan
        cutoff = truth.session_order_start.min()
        full = original.loc[
            (original.session_order_end < cutoff) & (original.report_order < cutoff)
        ]
        assert own.segment_id.eq(identity).all() and own.participant_id.eq(person).all()
        assert (
            own.session_order_end.max() < cutoff
            and full.session_order_end.max() < cutoff
        )
        for history, cal in [
            ("reset_half_history", own),
            ("full_original_history_control", full),
        ]:
            for method, template in models.items():
                p, info = predict(template, cal, query, columns, spec)
                for sample, value in zip(truth.sample_id, p, strict=True):
                    predictions.append(
                        dict(
                            sample_id=sample,
                            segment_id=identity,
                            original_participant_id=person,
                            segment_half=int(truth.segment_half.iloc[0]),
                            history=history,
                            method=method,
                            prediction_native=float(value),
                        )
                    )
                audits.append(
                    dict(
                        sample_id=truth.sample_id.iloc[0],
                        history=history,
                        method=method,
                        cutoff=cutoff,
                        training_ids=cal.sample_id.tolist(),
                        training_rows=len(cal),
                        training_latest_end=cal.session_order_end.max(),
                        warnings=info.get("warnings", []),
                        fallback=info.get("fallback"),
                    )
                )
        # Entire session's predictions are recorded before its real answers join history.
        own = ordered(pd.concat([own, truth], ignore_index=True))
    payload = dict(
        fingerprint=fingerprint,
        segment_id=identity,
        original_participant_id=person,
        half=int(segment.segment_half.iloc[0]),
        rows=len(segment),
        initial_training_ids=training.sample_id.tolist(),
        test_ids=test.sample_id.tolist(),
        inner_folds=[
            dict(train_ids=a.sample_id.tolist(), validation_ids=b.sample_id.tolist())
            for a, b, _ in folds
        ],
        raw_rf_settings=sum(groups.values()),
        effective_rf_settings=len(groups),
        rf_choice=rf_best,
        svr_choice=svr_best,
        rf_trials=rf_trials,
        svr_trials=svr_trials,
        predictions=predictions,
        audit=audits,
        seconds=time.monotonic() - start,
    )
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    temp.replace(dest)
    return f"DONE half{payload['half']} {person}: {len(segment)} sessions, train{len(training)}, test{len(test)}, RF depth{rf_best['depth']}/leaf{rf_best['leaf']}; {payload['seconds']:.1f}s"


def main():
    data, schema = read_package(DEFAULT_DATA)
    cohort = long_history(data, TRACK)
    spec = schema["tracks"][TRACK]
    columns = spec["feature_profiles"]["motion"]
    segments = split_people(cohort)
    OUT.mkdir(parents=True, exist_ok=True)
    segments.to_csv(OUT / "segment-observations.csv", index=False)
    n = int(segments.groupby("segment_id").size().max())
    leaf_limit = n // 2 + 1
    depth_limit = n - 1
    fingerprint = hashlib.sha256(
        Path(__file__).read_bytes()
        + (Path(DEFAULT_DATA) / "observations.csv").read_bytes()
        + Path(__file__).with_name("benchmark_fatigue_suite.py").read_bytes()
    ).hexdigest()
    lineage = []
    for identity, g in segments.groupby("segment_id"):
        lineage.append(
            dict(
                segment_id=identity,
                original_participant_id=g.participant_id.iloc[0],
                half=int(g.segment_half.iloc[0]),
                sessions=len(g),
                training_sessions=int(g.segment_split.eq("train").sum()),
                testing_sessions=int(g.segment_split.eq("test").sum()),
                start=g.session_order_start.min(),
                end=g.session_order_end.max(),
            )
        )
    pd.DataFrame(lineage).to_csv(OUT / "segment-summary.csv", index=False)
    (OUT / "provenance.json").write_text(
        json.dumps(
            dict(
                fingerprint=fingerprint,
                genuine_people=5,
                chronological_segments=10,
                genuine_sessions=len(cohort),
                segment_initial_training_sessions=int(
                    segments.segment_split.eq("train").sum()
                ),
                segment_test_sessions=int(segments.segment_split.eq("test").sum()),
                rf_leaf_range=[1, leaf_limit],
                rf_depth_range=[1, depth_limit],
                rf_also_unlimited=True,
                svr_configs=90,
                inner_time_folds=3,
                method="Split each original person by ordered complete-session count at floor(n/2). Each half first ceil(80%) train, remaining sessions test. Refit after each genuine answer. No data crosses halves in reset-half mode. Paired full-history controls use the same per-segment-selected settings and identical test sessions, with all genuinely earlier records of that original person.",
                uncertainty="Cluster paired uncertainty by original five people, never by ten supposedly independent recruits.",
                new_independent_validation=False,
                serving_models_changed=False,
            ),
            indent=2,
        )
    )
    with ProcessPoolExecutor(
        max_workers=6, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [
            pool.submit(
                tune_and_replay,
                segment,
                cohort.loc[cohort.participant_id.eq(segment.participant_id.iloc[0])],
                spec,
                columns,
                leaf_limit,
                depth_limit,
                fingerprint,
            )
            for _, segment in segments.groupby("segment_id")
        ]
        for task in as_completed(jobs):
            print(task.result(), flush=True)
    checkpoints = [
        json.loads(p.read_text()) for p in (OUT / "checkpoints").glob("*.json")
    ]
    assert len(checkpoints) == 10 and all(
        c["fingerprint"] == fingerprint for c in checkpoints
    )
    records = pd.DataFrame([p for c in checkpoints for p in c["predictions"]])
    records.to_csv(OUT / "predictions.csv", index=False)
    index = segments.set_index("sample_id", drop=False)
    expected = set(segments.loc[segments.segment_split.eq("test"), "sample_id"])
    results = []
    seg_results = []
    for (history, method), g in records.groupby(["history", "method"]):
        assert len(g) == len(expected) and set(g.sample_id) == expected
        frame = index.loc[g.sample_id]
        score = score_frame(frame, g.prediction_native.to_numpy(), spec)
        results.append(dict(history=history, method=method, **score))
        for identity, sg in g.groupby("segment_id"):
            s = score_frame(
                index.loc[sg.sample_id], sg.prediction_native.to_numpy(), spec
            )
            seg_results.append(
                dict(
                    segment_id=identity,
                    original_participant_id=sg.original_participant_id.iloc[0],
                    history=history,
                    method=method,
                    mae=s["mae_scale_points_0_10"],
                    rmse=s["rmse_scale_points_0_10"],
                    reports=len(sg),
                )
            )
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    pd.DataFrame(
        [{k: v for k, v in r.items() if k != "per_person"} for r in results]
    ).to_csv(OUT / "leaderboard.csv", index=False)
    pd.DataFrame(seg_results).to_csv(OUT / "per-segment.csv", index=False)
    pd.DataFrame(
        [
            dict(history=r["history"], method=r["method"], **p)
            for r in results
            for p in r["per_person"]
        ]
    ).to_csv(OUT / "per-original-player.csv", index=False)
    # First-half matched controls must be exactly the same histories/predictions.
    first = records.loc[records.segment_half.eq(1)]
    for method, g in first.groupby("method"):
        a = g.loc[g.history.eq("reset_half_history")].set_index("sample_id")
        b = g.loc[g.history.eq("full_original_history_control")].set_index("sample_id")
        np.testing.assert_array_equal(
            a.prediction_native, b.loc[a.index, "prediction_native"]
        )
    # Current-RF full-history forecasts on old held-out IDs must reproduce the old replay.
    prior = pd.read_csv(
        ROOT / "reports/long-history-training-strategies/continuous-predictions.csv",
        float_precision="round_trip",
    )
    prior = prior.loc[
        prior.track.eq(TRACK) & prior.method.eq("personal_current_rf")
    ].set_index("sample_id")
    matched = records.loc[
        records.history.eq("full_original_history_control")
        & records.method.eq("rf_current_depth6_leaf3")
        & records.sample_id.isin(prior.index)
    ]
    for row in matched.itertuples():
        assert np.isclose(
            row.prediction_native,
            prior.loc[row.sample_id, "prediction_native"],
            atol=1e-12,
            rtol=0,
        )
    rng = np.random.default_rng(42)
    contrasts = {}
    for history in records.history.unique():
        rf = next(
            r
            for r in results
            if r["history"] == history and r["method"] == "rf_segment_tuned"
        )
        svr = next(
            r
            for r in results
            if r["history"] == history and r["method"] == "linear_svr_segment_tuned"
        )
        ar = {p["participant_id"]: p["mae_scale_points_0_10"] for p in rf["per_person"]}
        br = {
            p["participant_id"]: p["mae_scale_points_0_10"] for p in svr["per_person"]
        }
        diff = np.array([br[p] - ar[p] for p in sorted(ar)])
        contrasts[history] = dict(
            svr_minus_rf_mae=float(diff.mean()),
            original_people_better_svr=int((diff < 0).sum()),
            original_people_better_rf=int((diff > 0).sum()),
            clustered_original_person_bootstrap_95_interval=np.quantile(
                rng.choice(diff, size=(10000, 5), replace=True).mean(axis=1),
                [0.025, 0.975],
            ).tolist(),
        )
    (OUT / "comparisons.json").write_text(json.dumps(contrasts, indent=2))
    verification = dict(
        real_independent_people=5,
        segments=10,
        genuine_sessions_retained_once=len(segments),
        test_sessions=len(expected),
        all_history_method_pairs_complete=len(results),
        first_half_control_predictions_exact=True,
        old_continuous_baseline_predictions_matched=len(matched),
        failed_svr_inner_fits=sum(
            "error" in t for c in checkpoints for t in c["svr_trials"]
        ),
        rf_raw_setting_segment_evaluations=sum(
            c["raw_rf_settings"] for c in checkpoints
        ),
        rf_fitted_representatives=sum(c["effective_rf_settings"] for c in checkpoints),
        serving_models_changed=False,
    )
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2))
    lines = [
        "# Five football players split into ten chronological segments",
        "",
        "Sensitivity test only: **five real people remain five real people**. Each original history is divided into first and second halves by complete-session order. No sessions, sensor values or genuine exertion answers are created or duplicated. The source has 694 sessions; the halves have 62–77 sessions each. Original participant IDs remain intact and segment IDs are separate lineage metadata.",
        "",
        "Each segment trains on its first ceil(80%) sessions and predicts its remaining later sessions. Both algorithms are tuned only inside that segment’s earlier training prefix with three expanding chronological folds. RF searches all meaningful integer leaf/depth settings using verified exact equivalence; Linear SVR uses the same prespecified 90 configurations as the earlier comparison. Models refit only after a complete session’s genuine answer is revealed. In reset-half mode the second half never uses the first half.",
        "",
        "A paired full-original-history control predicts the **same test sessions** with the **same segment-selected hyperparameters**, while retaining all that real person’s earlier answered sessions. This isolates loss of history; it is not a separately retuned best full-history model. Earlier first-half answers can enter the second-half control only after they actually precede its forecast. All first-half predictions must match their full-history controls exactly.",
        "",
        "These new test dates differ from the previous 136-session holdout, so scores cannot be compared directly with the old 0.678/0.685 results to infer an improvement from splitting. Original-person weighting and clustered uncertainty use five people. Segments are not ten independent recruits, and this creates no new population evidence.",
        "",
        "| Method | Ten segments, history reset | Same targets, full earlier history |",
        "|---|---:|---:|",
    ]
    for method in [
        "rf_segment_tuned",
        "linear_svr_segment_tuned",
        "rf_current_depth6_leaf3",
    ]:
        values = {
            r["history"]: r["mae_scale_points_0_10"]
            for r in results
            if r["method"] == method
        }
        lines.append(
            f"| {method} | {values['reset_half_history']:.6f} | {values['full_original_history_control']:.6f} |"
        )
    lines += [
        "",
        "## Segment sizes",
        "",
        "| Original player | Half | Sessions | Train | Test |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in lineage:
        lines.append(
            f"| {r['original_participant_id']} | {r['half']} | {r['sessions']} | {r['training_sessions']} | {r['testing_sessions']} |"
        )
    lines += [
        "",
        "## Evidence and limits",
        "",
        "All errors are MAE in original 0–10 whole-session exertion points; lower is better. These do not validate live current-fatigue predictions. Per-segment and original-person metrics, RMSE, bias, within-one-point and severe high-score underestimation are saved separately. This is reused retrospective evidence; no live model or measured-player database is changed.",
        "",
        "segment-observations.csv retains all source rows and adds segment lineage/split columns. segment-summary.csv lists exact counts and dates. checkpoints/ records every RF representative, SVR configuration, earlier fold, chosen parameters and forecast-time training IDs. predictions.csv has all six complete method/history comparisons; comparisons.json uses the original five players for uncertainty.",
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
        "ERRORS "
        + json.dumps(
            [
                {k: r[k] for k in ["history", "method", "mae_scale_points_0_10"]}
                for r in results
            ]
        ),
        flush=True,
    )
    print(json.dumps(verification, indent=2), flush=True)


if __name__ == "__main__":
    main()
