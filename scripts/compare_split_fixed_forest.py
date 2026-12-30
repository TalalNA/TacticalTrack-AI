"""Add the requested fixed depth2/leaf8 forest to the matched split-history test."""

import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_fatigue_suite import DEFAULT_DATA, predict
from benchmark_shared_personal import long_history, ordered
from benchmark_split_player_histories import OUT as SPLIT
from benchmark_split_player_histories import TRACK
from fatigue_dataset import read_package, score_frame
from search_forest_structure import OUT as FOREST_RESULTS
from search_forest_structure import forest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/five-players-ten-segments-fixed-rf"


def job(segment, original, spec, columns, fingerprint):
    identity = segment.segment_id.iloc[0]
    person = segment.participant_id.iloc[0]
    dest = OUT / "checkpoints" / f"{identity.replace('/', '_')}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and json.loads(dest.read_text()).get("fingerprint") == fingerprint:
        return f"RESUMED {identity}"
    own = ordered(segment.loc[segment.segment_split.eq("train")])
    tail = ordered(segment.loc[segment.segment_split.eq("test")])
    records = []
    audits = []
    for _, truth in tail.groupby("session_id", sort=False):
        query = truth.copy()
        query["target_native"] = np.nan
        cutoff = truth.session_order_start.min()
        full = ordered(
            original.loc[
                (original.session_order_end < cutoff) & (original.report_order < cutoff)
            ]
        )
        for history, cal in [
            ("reset_half_history", own),
            ("full_original_history_control", full),
        ]:
            assert (
                cal.participant_id.eq(person).all()
                and cal.session_order_end.max() < cutoff
            )
            if history == "reset_half_history":
                assert cal.segment_id.eq(identity).all()
            p, info = predict(forest(2, 8), cal, query, columns, spec)
            for sample, value in zip(truth.sample_id, p, strict=True):
                records.append(
                    dict(
                        sample_id=sample,
                        segment_id=identity,
                        original_participant_id=person,
                        segment_half=int(truth.segment_half.iloc[0]),
                        history=history,
                        prediction_native=float(value),
                    )
                )
            audits.append(
                dict(
                    sample_id=truth.sample_id.iloc[0],
                    history=history,
                    cutoff=cutoff,
                    training_ids=cal.sample_id.tolist(),
                    warnings=info.get("warnings", []),
                )
            )
        own = ordered(pd.concat([own, truth], ignore_index=True))
    payload = dict(
        fingerprint=fingerprint,
        segment_id=identity,
        original_participant_id=person,
        initial_training_ids=segment.loc[
            segment.segment_split.eq("train"), "sample_id"
        ].tolist(),
        test_ids=tail.sample_id.tolist(),
        predictions=records,
        audit=audits,
    )
    dest.write_text(json.dumps(payload, indent=2, allow_nan=False))
    return f"DONE {identity}: {len(tail)} sessions"


def main():
    data, schema = read_package(DEFAULT_DATA)
    cohort = long_history(data, TRACK)
    spec = schema["tracks"][TRACK]
    # Same parsed numerical values and exact row assignments as the prior test.
    assignments = pd.read_csv(
        SPLIT / "segment-observations.csv", float_precision="round_trip"
    )
    segments = cohort.merge(
        assignments[
            [
                "sample_id",
                "original_participant_id",
                "segment_id",
                "segment_half",
                "segment_split",
            ]
        ],
        on="sample_id",
        validate="one_to_one",
    )
    fingerprint = hashlib.sha256(
        Path(__file__).read_bytes()
        + (SPLIT / "segment-observations.csv").read_bytes()
        + Path(__file__).with_name("benchmark_fatigue_suite.py").read_bytes()
    ).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(
        max_workers=5, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = [
            pool.submit(
                job,
                g,
                cohort.loc[cohort.participant_id.eq(g.participant_id.iloc[0])],
                spec,
                spec["feature_profiles"]["motion"],
                fingerprint,
            )
            for _, g in segments.groupby("segment_id")
        ]
        for task in as_completed(jobs):
            print(task.result(), flush=True)
    checkpoints = [
        json.loads(p.read_text()) for p in (OUT / "checkpoints").glob("*.json")
    ]
    assert len(checkpoints) == 10 and all(
        c["fingerprint"] == fingerprint for c in checkpoints
    )
    pred = pd.DataFrame([r for c in checkpoints for r in c["predictions"]])
    expected = set(segments.loc[segments.segment_split.eq("test"), "sample_id"])
    indexed = segments.set_index("sample_id", drop=False)
    scores = {}
    for history, g in pred.groupby("history"):
        assert (
            len(g) == len(expected)
            and not g.sample_id.duplicated().any()
            and set(g.sample_id) == expected
        )
        scores[history] = score_frame(
            indexed.loc[g.sample_id], g.prediction_native.to_numpy(), spec
        )
    # Same source rows and strict earlier histories in both conditions.
    for c in checkpoints:
        for a in c["audit"]:
            actual = indexed.loc[a["training_ids"]]
            assert actual.participant_id.eq(c["original_participant_id"]).all()
            assert (actual.session_order_end < a["cutoff"]).all() and (
                actual.report_order < a["cutoff"]
            ).all()
            source = segments.loc[
                segments.participant_id.eq(c["original_participant_id"])
            ]
            if a["history"] == "reset_half_history":
                source = source.loc[source.segment_id.eq(c["segment_id"])]
            want = ordered(
                source.loc[
                    (source.session_order_end < a["cutoff"])
                    & (source.report_order < a["cutoff"])
                ]
            )
            assert actual.sample_id.tolist() == want.sample_id.tolist()
    first = pred.loc[pred.segment_half.eq(1)]
    a = first.loc[first.history.eq("reset_half_history")].set_index("sample_id")
    b = first.loc[first.history.eq("full_original_history_control")].set_index(
        "sample_id"
    )
    np.testing.assert_array_equal(
        a.prediction_native, b.loc[a.index, "prediction_native"]
    )
    prior = pd.read_csv(
        FOREST_RESULTS / "predictions.csv", float_precision="round_trip"
    )
    prior = prior.loc[prior.configuration.eq("global_three_fold_selected")].set_index(
        "sample_id"
    )
    overlap = pred.loc[
        pred.history.eq("full_original_history_control")
        & pred.sample_id.isin(prior.index)
    ]
    for r in overlap.itertuples():
        assert np.isclose(
            r.prediction_native,
            prior.loc[r.sample_id, "prediction_native"],
            atol=1e-12,
            rtol=0,
        )
    baseline = json.load(open(SPLIT / "metrics.json"))
    comparison = [
        dict(
            history=r["history"],
            method=r["method"],
            mae=r["mae_scale_points_0_10"],
            rmse=r["rmse_scale_points_0_10"],
        )
        for r in baseline
    ]
    comparison += [
        dict(
            history=h,
            method="fixed_rf_depth2_leaf8",
            mae=s["mae_scale_points_0_10"],
            rmse=s["rmse_scale_points_0_10"],
        )
        for h, s in scores.items()
    ]
    (OUT / "metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False))
    pred.to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(comparison).to_csv(OUT / "comparison.csv", index=False)
    (OUT / "verification.json").write_text(
        json.dumps(
            dict(
                fingerprint=fingerprint,
                real_people=5,
                segments=10,
                source_sessions=694,
                test_sessions=len(expected),
                trees=250,
                max_depth=2,
                min_samples_leaf=8,
                seed=42,
                first_half_control_predictions_exact=True,
                prior_tuned_rf_continuous_predictions_reproduced=len(overlap),
                strict_earlier_history_checked=True,
                hyperparameters_retuned=False,
                scope="Fixed configuration requested after prior studies; exploratory sensitivity on reused data, not an independently chosen pre-test configuration for the early-half test dates.",
                serving_models_changed=False,
            ),
            indent=2,
        )
    )
    lines = [
        "# Fixed depth2/leaf8 Random Forest on ten segments",
        "",
        "The exact requested model: 250 trees, maximum depth2, minimum leaf8, seed42. It is not the RF retuned separately inside each half. Same ten chronological segments of five real players, 694 source sessions and 134 later test sessions as the preceding split-history experiment. Predict, reveal the genuine session-exertion answer, then refit on earlier history only.",
        "",
        "| Model | Reset each half: MAE | Full earlier history, same test sessions: MAE |",
        "|---|---:|---:|",
    ]
    methods = [
        "rf_current_depth6_leaf3",
        "fixed_rf_depth2_leaf8",
        "rf_segment_tuned",
        "linear_svr_segment_tuned",
    ]
    for method in methods:
        r = {x["history"]: x["mae"] for x in comparison if x["method"] == method}
        lines.append(
            f"| {method} | {r['reset_half_history']:.6f} | {r['full_original_history_control']:.6f} |"
        )
    lines += [
        "",
        "These scores are comparable within this table because every model uses the same new test sessions. They are not directly comparable with the previous full-history 136-session scores. First-half reset/control predictions agree exactly; the 67 overlapping second-half full-history forecasts reproduce the previous depth2/leaf8 replay. All training IDs and forecast cutoffs are saved and independently checked.",
        "",
        "This is a fixed-setting sensitivity experiment requested after examining earlier outcomes. The configuration was originally selected using the previous full histories, which overlap the early-half test periods; it must not be called independently tuned before those early-half tests. The separate per-segment tuned rows use their own earlier folds. There remain five genuinely independent people. These are retrospective whole-session exertion outcomes, not validation of live current fatigue. No serving model or measured store is modified.",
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
        "FIXED 2/8 ERRORS "
        + json.dumps({h: s["mae_scale_points_0_10"] for h, s in scores.items()}),
        flush=True,
    )
    print("OLD-FORECAST MATCHES " + str(len(overlap)), flush=True)


if __name__ == "__main__":
    main()
