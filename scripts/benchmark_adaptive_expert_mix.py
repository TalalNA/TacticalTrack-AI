"""Causal adaptive experts on known-person whole and split live-update tests.

Routing functions receive current measured features and expert predictions,
but ONLY previously revealed genuine answers. No current-answer oracle routing.
Expert parameters are the existing benchmark candidates, not freshly promoted
serving models. Split histories remain ten segments from five real people.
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
from benchmark_fatigue_suite import DEFAULT_DATA, predict
from benchmark_shared_personal import long_history, ordered
from fatigue_dataset import read_package, score_frame
from search_forest_structure import TRACK, forest
from sklearn.linear_model import Ridge
from sklearn.svm import LinearSVR

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/adaptive-rf-svr-mixture"
EXPERTS = ["rf_current_6_3", "rf_tuned_2_8", "linear_svr"]
SENSOR_CONTEXT = [
    "duration_s",
    "distance_from_speed_m",
    "mean_speed_mps",
    "p95_speed_mps",
    "speed_std_mps",
    "stationary_ratio",
    "running_ratio",
    "sprinting_ratio",
    "mean_positive_acceleration_mps2",
    "mean_deceleration_mps2",
    "high_acceleration_ratio",
    "high_deceleration_ratio",
]
SENSOR_CONTEXT = ["soc_" + name for name in SENSOR_CONTEXT]
POLICIES = EXPERTS + [
    "equal_rf_svr",
    "equal_three",
    "recent_winner_10",
    "recent_soft_blend_20",
    "convex_past_blend",
    "context_hard",
    "context_soft",
]
WEIGHTS = np.array(
    [(a / 10, b / 10, (10 - a - b) / 10) for a in range(11) for b in range(11 - a)]
)


def softmax(values):
    values = np.asarray(values, float)
    e = np.exp(values - values.max())
    return e / e.sum()


def context_vector(row, expert_predictions, past_predictions, past_truth, n_training):
    if len(past_truth):
        recent = np.mean(abs(past_predictions[-10:] - past_truth[-10:, None]), axis=0)
    else:
        recent = np.full(3, np.nan)
    return np.r_[
        row[SENSOR_CONTEXT].to_numpy(float),
        expert_predictions,
        recent,
        np.ptp(expert_predictions),
        n_training,
    ]


def route(
    policy,
    past_predictions,
    past_truth,
    past_context,
    current_predictions,
    current_context,
):
    """No argument accepts the current answer: selection happens before reveal."""
    past_predictions = np.asarray(past_predictions, float).reshape(-1, 3)
    past_truth = np.asarray(past_truth, float)
    if policy in EXPERTS:
        weights = np.eye(3)[EXPERTS.index(policy)]
    elif policy == "equal_rf_svr":
        weights = np.array([0.0, 0.5, 0.5])
    elif policy == "equal_three":
        weights = np.full(3, 1 / 3)
    elif len(past_truth) < 12:
        weights = np.full(3, 1 / 3)
    elif policy == "recent_winner_10":
        loss = np.mean(abs(past_predictions[-10:] - past_truth[-10:, None]), axis=0)
        weights = np.eye(3)[np.argmin(loss)]
    elif policy == "recent_soft_blend_20":
        loss = np.mean(abs(past_predictions[-20:] - past_truth[-20:, None]), axis=0)
        weights = softmax(-loss / 0.5)
    elif policy == "convex_past_blend":
        losses = np.mean(
            abs(past_predictions @ WEIGHTS.T - past_truth[:, None]), axis=0
        )
        best = min(
            range(len(WEIGHTS)),
            key=lambda i: (losses[i], np.sum((WEIGHTS[i] - 1 / 3) ** 2), i),
        )
        weights = WEIGHTS[best]
    elif policy in ["context_hard", "context_soft"]:
        x = np.asarray(past_context, float)
        q = np.asarray(current_context, float)
        # Only earlier routing examples fit imputation and scaling.
        keep = np.isfinite(x).any(axis=0)
        x = x[:, keep]
        q = q[keep]
        med = np.array(
            [np.median(x[np.isfinite(x[:, j]), j]) for j in range(x.shape[1])]
        )
        x = np.where(np.isfinite(x), x, med)
        q = np.where(np.isfinite(q), q, med)
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std[std < 1e-12] = 1
        error = abs(past_predictions - past_truth[:, None])
        relative = error - error.mean(axis=1, keepdims=True)
        advantage = (
            Ridge(alpha=100)
            .fit((x - mean) / std, relative)
            .predict(((q - mean) / std)[None, :])[0]
        )
        weights = (
            np.eye(3)[np.argmin(advantage)]
            if policy == "context_hard"
            else softmax(-advantage / 0.25)
        )
    else:
        raise ValueError("Unknown policy")
    value = float(np.dot(weights, current_predictions))
    if not np.isfinite(value) or not np.isfinite(weights).all():
        raise ValueError("Nonfinite route")
    assert (weights >= 0).all() and np.isclose(weights.sum(), 1)
    return value, weights


def history_job(
    protocol, history, real_source, svr_parameters, spec, columns, fingerprint
):
    identity = history.history_id.iloc[0]
    person = history.participant_id.iloc[0]
    dest = OUT / "checkpoints" / protocol / f"{identity.replace('/', '_')}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and json.loads(dest.read_text()).get("fingerprint") == fingerprint:
        return f"RESUMED {protocol} {identity}"
    history = ordered(history)
    warmup = 20
    start = time.monotonic()
    assert history.session_id.is_unique and len(history) > warmup + 20
    models = [forest(6, 3), forest(2, 8), LinearSVR(**svr_parameters)]
    base_predictions = []
    truth = []
    contexts = []
    rows = []
    audit = []
    for position in range(warmup, len(history)):
        calibration = history.iloc[:position]
        answer = history.iloc[position : position + 1]
        query = answer.copy()
        query["target_native"] = np.nan
        assert calibration.session_order_end.max() < answer.session_order_start.iloc[0]
        predictions = []
        warning = []
        for template in models:
            p, info = predict(template, calibration, query, columns, spec)
            predictions.append(float(p[0]))
            warning.extend(info.get("warnings", []))
        predictions = np.array(predictions)
        vector = context_vector(
            answer.iloc[0],
            predictions,
            np.array(base_predictions).reshape(-1, 3),
            np.array(truth),
            len(calibration),
        )
        rows.append(
            dict(
                sample_id=answer.sample_id.iloc[0],
                history_id=identity,
                original_participant_id=person,
                forecast_split=answer.forecast_split.iloc[0],
                predictions=predictions.tolist(),
                context=[float(v) if np.isfinite(v) else None for v in vector],
                answer=float(answer.target_native.iloc[0]),
            )
        )
        audit.append(
            dict(
                sample_id=answer.sample_id.iloc[0],
                training_ids=calibration.sample_id.tolist(),
                training_latest_end=calibration.session_order_end.max(),
                forecast_start=answer.session_order_start.iloc[0],
                warnings=sorted(set(warning)),
            )
        )
        # Only after recording all expert forecasts does its genuine answer join the log.
        base_predictions.append(predictions)
        truth.append(float(answer.target_native.iloc[0]))
        contexts.append(vector)
    P = np.asarray(base_predictions)
    Y = np.asarray(truth)
    X = np.asarray(contexts)
    initial_count = sum(r["forecast_split"] == "train" for r in rows)
    validation_size = max(1, int(np.ceil(initial_count * 0.3)))
    validation_start = initial_count - validation_size
    assert validation_start >= 12
    validation = []
    for policy in POLICIES:
        output = []
        for i in range(validation_start, initial_count):
            value, _ = route(policy, P[:i], Y[:i], X[:i], P[i], X[i])
            output.append(value)
        error = np.array(output) - Y[validation_start:initial_count]
        validation.append(
            dict(
                policy=policy,
                mae=float(np.mean(abs(error))),
                rmse=float(np.sqrt(np.mean(error**2))),
            )
        )
    chosen = min(
        validation, key=lambda v: (v["mae"], v["rmse"], POLICIES.index(v["policy"]))
    )["policy"]
    records = []
    for i in range(initial_count, len(rows)):
        for policy in POLICIES + ["earlier_selected_policy"]:
            used = chosen if policy == "earlier_selected_policy" else policy
            value, weights = route(used, P[:i], Y[:i], X[:i], P[i], X[i])
            records.append(
                dict(
                    sample_id=rows[i]["sample_id"],
                    history_id=identity,
                    original_participant_id=person,
                    policy=policy,
                    used_policy=used,
                    prediction_native=value,
                    weights=weights.tolist(),
                    prior_resolved_forecast_ids=[r["sample_id"] for r in rows[:i]],
                )
            )
    payload = dict(
        fingerprint=fingerprint,
        protocol=protocol,
        history_id=identity,
        original_participant_id=person,
        svr_parameters=svr_parameters,
        warmup_sessions=warmup,
        chosen_policy=chosen,
        validation_scores=validation,
        meta_validation_ids=[
            r["sample_id"] for r in rows[validation_start:initial_count]
        ],
        initial_gate_calibration_ids=[r["sample_id"] for r in rows[:initial_count]],
        test_ids=[r["sample_id"] for r in rows[initial_count:]],
        base_forecasts=rows,
        base_audit=audit,
        predictions=records,
        seconds=time.monotonic() - start,
    )
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    temp.replace(dest)
    return f"DONE {protocol} {identity}: chose {chosen}; {len(rows) - initial_count} test sessions; {payload['seconds']:.1f}s"


def main():
    data, schema = read_package(DEFAULT_DATA)
    cohort = long_history(data, TRACK)
    spec = schema["tracks"][TRACK]
    columns = spec["feature_profiles"]["motion"]
    global_svr = json.load(
        open(ROOT / "reports/linear-svr-live-vs-tuned-forest/metrics.json")
    )["global_earlier_choice"]["parameters"]
    segment_assignments = pd.read_csv(
        ROOT / "reports/five-players-ten-segments/segment-observations.csv",
        float_precision="round_trip",
    )
    segmented = cohort.merge(
        segment_assignments[["sample_id", "segment_id", "segment_split"]],
        on="sample_id",
        validate="one_to_one",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    versions = {
        p: metadata.version(p) for p in ["numpy", "pandas", "scikit-learn", "scipy"]
    }
    fingerprint = hashlib.sha256(
        Path(__file__).read_bytes()
        + (Path(DEFAULT_DATA) / "observations.csv").read_bytes()
        + Path(__file__).with_name("benchmark_fatigue_suite.py").read_bytes()
        + json.dumps(versions, sort_keys=True).encode()
    ).hexdigest()
    (OUT / "provenance.json").write_text(
        json.dumps(
            dict(
                fingerprint=fingerprint,
                versions=versions,
                experts=EXPERTS,
                policies=POLICIES,
                sensor_context=SENSOR_CONTEXT,
                meta_features="12 measured motion features, 3 current expert predictions, 3 prior ten-forecast MAEs, expert disagreement and available training count",
                gate="Ridge alpha100 predicting relative expert absolute error; hard argmin or softmax temperature.25; fitted on resolved earlier forecast examples only",
                recent_policy="last10 winner or last20 softmax with temperature.5",
                convex_policy="66 three-expert nonnegative sum-one weights in steps of.1; fit only earlier genuine answered forecasts",
                warmup=20,
                meta_selection="Each history last30% of initial resolved forecast calibration log validates the 10 fixed recipes; select earlier MAE then RMSE and prespecified order. Selected recipe fixed during outer test; its weights/gate refit only after answers.",
                scope="Reused retrospective session-exertion data. Ten segments still represent five independent people. Earlier calibration forecasts are reconstructed conditional on the existing base-expert hyperparameters; they are not independently prospectively tuned forecasts. Split fixed RF2/8 candidate was chosen in prior analyses overlapping early-half periods, so this remains sensitivity evidence.",
                serving_models_changed=False,
                new_independent_validation=False,
            ),
            indent=2,
        )
    )
    jobs = []
    with ProcessPoolExecutor(
        max_workers=6, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for person, g in cohort.groupby("participant_id"):
            g = g.copy()
            g["history_id"] = person
            g["forecast_split"] = g["split"]
            jobs.append(
                pool.submit(
                    history_job,
                    "whole_136",
                    g,
                    cohort.loc[cohort.participant_id.eq(person)],
                    global_svr,
                    spec,
                    columns,
                    fingerprint,
                )
            )
        for identity, g in segmented.groupby("segment_id"):
            g = g.copy()
            g["history_id"] = identity
            g["forecast_split"] = g["segment_split"]
            saved = json.load(
                open(
                    ROOT
                    / "reports/five-players-ten-segments/checkpoints"
                    / f"{identity.replace('/', '_')}.json"
                )
            )
            jobs.append(
                pool.submit(
                    history_job,
                    "segments_134",
                    g,
                    cohort.loc[cohort.participant_id.eq(g.participant_id.iloc[0])],
                    saved["svr_choice"]["parameters"],
                    spec,
                    columns,
                    fingerprint,
                )
            )
        for job in as_completed(jobs):
            print(job.result(), flush=True)
    summary = []
    flat_predictions = []
    choices = []
    verification = []
    source_index = cohort.set_index("sample_id", drop=False)
    for protocol, expected_data, split_column, history_column in [
        ("whole_136", cohort, "split", "participant_id"),
        ("segments_134", segmented, "segment_split", "segment_id"),
    ]:
        checkpoints = [
            json.loads(p.read_text())
            for p in (OUT / "checkpoints" / protocol).glob("*.json")
        ]
        assert {c["history_id"] for c in checkpoints} == set(
            expected_data[history_column]
        )
        expected = set(
            expected_data.loc[expected_data[split_column].eq("test"), "sample_id"]
        )
        for c in checkpoints:
            assert c["fingerprint"] == fingerprint
            first_test = source_index.loc[c["test_ids"], "session_order_start"].min()
            assert (
                source_index.loc[c["meta_validation_ids"], "session_order_end"]
                < first_test
            ).all()
            assert not set(c["initial_gate_calibration_ids"]) & set(c["test_ids"])
            choices.append(
                dict(
                    protocol=protocol,
                    history_id=c["history_id"],
                    original_participant_id=c["original_participant_id"],
                    chosen_policy=c["chosen_policy"],
                )
            )
            for a in c["base_audit"]:
                assert a["training_latest_end"] < a["forecast_start"]
        for policy in POLICIES + ["earlier_selected_policy"]:
            records = [
                r
                for c in checkpoints
                for r in c["predictions"]
                if r["policy"] == policy
            ]
            assert (
                len(records) == len(expected)
                and {r["sample_id"] for r in records} == expected
            )
            s = score_frame(
                source_index.loc[[r["sample_id"] for r in records]],
                [r["prediction_native"] for r in records],
                spec,
            )
            summary.append(dict(protocol=protocol, policy=policy, **s))
            flat_predictions.extend(dict(protocol=protocol, **r) for r in records)
        # Every base expert must reproduce the preceding matched benchmark.
        if protocol == "whole_136":
            previous = pd.read_csv(
                ROOT / "reports/linear-svr-live-vs-tuned-forest/predictions.csv",
                float_precision="round_trip",
            )
            references = {
                "rf_tuned_2_8": previous.loc[
                    previous.configuration.eq("tuned_rf_depth2_leaf8")
                ].set_index("sample_id"),
                "linear_svr": previous.loc[
                    previous.configuration.eq("linear_svr_global_tuned")
                ].set_index("sample_id"),
            }
            old = pd.read_csv(
                ROOT
                / "reports/long-history-training-strategies/continuous-predictions.csv",
                float_precision="round_trip",
            )
            references["rf_current_6_3"] = old.loc[
                old.track.eq(TRACK) & old.method.eq("personal_current_rf")
            ].set_index("sample_id")
        else:
            old = pd.read_csv(
                ROOT / "reports/five-players-ten-segments/predictions.csv",
                float_precision="round_trip",
            )
            references = {
                "rf_current_6_3": old.loc[
                    old.history.eq("reset_half_history")
                    & old.method.eq("rf_current_depth6_leaf3")
                ].set_index("sample_id"),
                "linear_svr": old.loc[
                    old.history.eq("reset_half_history")
                    & old.method.eq("linear_svr_segment_tuned")
                ].set_index("sample_id"),
            }
            oldrf = pd.read_csv(
                ROOT / "reports/five-players-ten-segments-fixed-rf/predictions.csv",
                float_precision="round_trip",
            )
            references["rf_tuned_2_8"] = oldrf.loc[
                oldrf.history.eq("reset_half_history")
            ].set_index("sample_id")
        for expert in EXPERTS:
            records = [
                r
                for c in checkpoints
                for r in c["predictions"]
                if r["policy"] == expert
            ]
            for r in records:
                assert np.isclose(
                    r["prediction_native"],
                    references[expert].loc[r["sample_id"], "prediction_native"],
                    atol=1e-12,
                    rtol=0,
                )
        verification.append(
            dict(
                protocol=protocol,
                real_people=5,
                histories=len(checkpoints),
                test_sessions=len(expected),
                all_three_base_experts_reproduced_exactly=True,
                policy_groups=11,
            )
        )
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    pd.DataFrame(
        [{k: v for k, v in s.items() if k != "per_person"} for s in summary]
    ).to_csv(OUT / "leaderboard.csv", index=False)
    pd.DataFrame(flat_predictions).to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(choices).to_csv(OUT / "earlier-policy-choices.csv", index=False)
    pd.DataFrame(
        [
            dict(protocol=s["protocol"], policy=s["policy"], **p)
            for s in summary
            for p in s["per_person"]
        ]
    ).to_csv(OUT / "per-original-player.csv", index=False)
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2))
    lines = [
        "# Adaptive Random Forest / Linear SVR mixtures",
        "",
        "A forecast never knows which expert will have the lowest current error. These rules choose or blend experts using earlier resolved forecast errors, current measured motion features and current expert predictions. No routing function receives the current genuine answer. The three experts are current RF depth6/leaf3, RF depth2/leaf8 (both250 trees, seed42), and the matched LinearSVR. Each expert retrains after each completed session’s genuine answer.",
        "",
        "Two separate reused tests: original five full histories / 136 later sessions; and ten reset chronological segments of the same five people / 134 test sessions. No new people or labels are fabricated. Original-person weighting and uncertainty use five real people. The underlying expert forecasts reproduce the preceding benchmarks exactly.",
        "",
        "Each history reconstructs base forecasts after a 20-session warmup, always fitting bases on earlier data only. Initial training-period forecast logs calibrate routing. Their final30% compares ten prespecified recipes; the earlier-selected recipe is then fixed for later test sessions, while its historical-error weights and Ridge gate can update only after a genuine answer. The reconstructed earlier forecasts condition on the fixed expert hyperparameters from prior studies; this does not make them independently tuned historical forecasts. All routing calibration answers still precede that history’s outer test.",
        "",
        "Context gate: weighted expert-relative absolute errors are learned with Ridge alpha100 using measured motion, three expert scores, prior ten-forecast MAEs, disagreement and training-history count. It either selects the estimated lowest-error expert or blends using temperature.25. Recent-error recipes use fixed windows10/20; convex weighting searches66 nonnegative sum-one triples on genuine previous answers only. All recipes are fixed before this experiment; no test-answer oracle is included.",
        "",
        "| Protocol | Policy | MAE /10 | RMSE /10 | Within one point | High-report underestimate >1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for s in summary:
        high = s["high_report_underestimated_over_one_scale_point_fraction"]
        h = "—" if high is None else f"{high:.1%}"
        lines.append(
            f"| {s['protocol']} | {s['policy']} | {s['mae_scale_points_0_10']:.6f} | {s['rmse_scale_points_0_10']:.6f} | {s['within_one_scale_point_fraction']:.1%} | {h} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "The earlier_selected_policy row evaluates the complete selection procedure using earlier validation only. The lowest outer row is descriptive and must not replace that rule or receive a fresh-validation claim. This is retrospective session-exertion research, not validated live current-fatigue performance. Split fixed RF2/8 settings were previously selected on overlapping full histories, so segment results remain sensitivity evidence. More flexible routing can overfit a small prior log. No serving model or measured-player store is changed.",
        "",
        "provenance.json records all recipes and constants; checkpoints/ stores every expert prediction, earlier feature context, genuine resolved answer, routing calibration period and forecast-time training IDs. predictions.csv includes every forecast’s routing weights and earlier resolved forecast IDs. per-original-player.csv preserves five-person evidence. earlier-policy-choices.csv shows what each history selected before its test.",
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
        "HYBRID ERRORS "
        + json.dumps(
            [
                {k: s[k] for k in ["protocol", "policy", "mae_scale_points_0_10"]}
                for s in summary
            ]
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
