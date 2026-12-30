"""Known-person chronological comparison of training strategies on long histories.

Each eligible person needs >=50 independent visits/days. Original chronological
outer holdouts remain consumed. Shared bases exclude the target person and ALL
other people's outer-test rows. Every donor's session AND answer order precede
this target's evaluation cutoff. No live serving/store writes.
"""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_fatigue_extended import registry as extra_registry
from benchmark_fatigue_suite import DEFAULT_DATA, native, predict, prepare
from benchmark_fatigue_suite import registry as original_registry
from fatigue_dataset import read_package, scale_position, score_frame
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/long-history-training-strategies"
MIN_SESSIONS = 50
MODES = ["personal", "shared_only", "shared_personal_bias", "shared_personal_ridge"]


def registry():
    return {**original_registry(), **extra_registry()}


def ordered(frame):
    return frame.sort_values(["session_order_start", "report_order", "sample_id"])


def before(frame, cutoff):
    # Parse within one native track: calendar-date order is not an inferred UTC clock.
    end = pd.to_datetime(frame.session_order_end, format="mixed", utc=True)
    answer = pd.to_datetime(frame.report_order, format="mixed", utc=True)
    limit = pd.Timestamp(cutoff)
    if limit.tzinfo is None:
        limit = limit.tz_localize("UTC")
    return (end < limit) & (answer < limit)


def long_history(data, track):
    local = data.loc[data.track_id.eq(track) & data.benchmark_eligible].copy()
    counts = local.groupby("participant_id").session_id.nunique()
    eligible = counts.index[counts >= MIN_SESSIONS]
    return local.loc[local.participant_id.isin(eligible)]


def donors_before(data, track, person, cutoff):
    donor = data.loc[
        data.track_id.eq(track)
        & data.participant_id.ne(person)
        & data.split.eq("train")
    ].copy()
    donor = donor.loc[before(donor, cutoff)]
    if donor.empty:
        raise ValueError("No eligible earlier non-target donor history")
    if person in set(donor.participant_id) or not donor.split.eq("train").all():
        raise ValueError("Donor leakage")
    return ordered(donor)


def correct(base_cal, base_query, cal, query, columns, spec, mode, param):
    position_cal = scale_position(base_cal, spec)
    position_query = scale_position(base_query, spec)
    residual = scale_position(cal.target_native, spec) - position_cal
    w = cal.session_weight.to_numpy(float)
    if mode == "shared_personal_bias":
        n = cal.session_id.nunique()
        correction = float(np.average(residual, weights=w)) * n / (n + param)
        return native(position_query + correction, spec)
    if mode == "shared_personal_ridge":
        x, q, _ = prepare(cal, query, columns)
        fit = Ridge(alpha=param).fit(x, residual, sample_weight=w)
        return native(position_query + fit.predict(q), spec)
    raise ValueError("Unknown correction")


def fit_modes(template, cal, query, donors, columns, spec, requested=None):
    """Two base fits supply four modes; corrections never fit query answers."""
    output = {}
    audit = {}
    try:
        if requested is not None and "personal" not in requested:
            raise LookupError("personal_fit_not_requested")
        p, info = predict(template, cal, query, columns, spec)
        output["personal"] = [(None, p)]
        audit["personal"] = info
    except Exception as e:
        audit["personal"] = {"error": type(e).__name__ + ": " + str(e)[:1000]}
    if requested is not None and not any(m != "personal" for m in requested):
        return output, audit
    # History controls are person histories, not shared sensor learners.
    if isinstance(template, dict) and template.get("kind") == "history":
        return output, audit
    try:
        combined = pd.concat([cal, query], ignore_index=True)
        p, info = predict(template, donors, combined, columns, spec)
        pc, pq = p[: len(cal)], p[len(cal) :]
        output["shared_only"] = [(None, pq)]
        audit["shared_base"] = info
        output["shared_personal_bias"] = [
            (k, correct(pc, pq, cal, query, columns, spec, "shared_personal_bias", k))
            for k in (0, 10, 30)
        ]
        output["shared_personal_ridge"] = [
            (a, correct(pc, pq, cal, query, columns, spec, "shared_personal_ridge", a))
            for a in (4, 40)
        ]
    except Exception as e:
        audit["shared_base"] = {"error": type(e).__name__ + ": " + str(e)[:1000]}
    return output, audit


def evaluate(person, data, spec, columns, models):
    person = ordered(person)
    track = person.track_id.iloc[0]
    identity = person.participant_id.iloc[0]
    train = person.loc[person.split.eq("train")]
    test = person.loc[person.split.eq("test")]
    initial = train.loc[train.inner_split.eq("train")]
    validation = train.loc[train.inner_split.eq("validation")]
    vi = validation.session_order_start.min()
    to = test.session_order_start.min()
    di = donors_before(data, track, identity, vi)
    do = donors_before(data, track, identity, to)
    audit = dict(
        inner_cutoff=vi,
        outer_cutoff=to,
        inner_donor_ids=di.sample_id.tolist(),
        outer_donor_ids=do.sample_id.tolist(),
        inner_personal_ids=initial.sample_id.tolist(),
        outer_personal_ids=train.sample_id.tolist(),
        validation_ids=validation.sample_id.tolist(),
        test_ids=test.sample_id.tolist(),
        inner_donor_people=di.participant_id.nunique(),
        outer_donor_people=do.participant_id.nunique(),
        inner_donor_sessions=di.session_id.nunique(),
        outer_donor_sessions=do.session_id.nunique(),
    )
    results = {}
    for family, configs in models.items():
        candidates = {m: [] for m in MODES}
        attempts = []
        for index, template in enumerate(configs):
            start = time.monotonic()
            preds, fit_audit = fit_modes(
                template, initial, validation, di, columns, spec
            )
            attempts.append(
                dict(
                    config=index, fit_audit=fit_audit, seconds=time.monotonic() - start
                )
            )
            for mode, variants in preds.items():
                for parameter, p in variants:
                    s = score_frame(validation, p, spec)
                    candidates[mode].append(
                        dict(
                            config=index,
                            parameter=parameter,
                            inner_mae=s["mae_scale_points_0_10"],
                            inner_rmse=s["rmse_scale_points_0_10"],
                            validation_prediction_native=p.tolist(),
                        )
                    )
        # Reuse a base fit across modes selecting the same earlier-only config.
        chosen_by_mode = {}
        for mode, choices in candidates.items():
            if choices:
                chosen_by_mode[mode] = min(
                    choices,
                    key=lambda z: (
                        z["inner_mae"],
                        z["inner_rmse"],
                        z["config"],
                        z["parameter"] if z["parameter"] is not None else -1,
                    ),
                )
        outer_cache = {}
        for mode, choices in candidates.items():
            if not choices:
                continue
            chosen = chosen_by_mode[mode]
            ci = chosen["config"]
            if ci not in outer_cache:
                outer_cache[ci] = fit_modes(
                    configs[ci],
                    train,
                    test,
                    do,
                    columns,
                    spec,
                    requested={
                        m for m, c in chosen_by_mode.items() if c["config"] == ci
                    },
                )
            predictions, fit_audit = outer_cache[ci]
            item = dict(**chosen, outer_audit=fit_audit)
            if mode not in predictions:
                item["outer_error"] = "Selected mode could not refit; see outer_audit"
            else:
                p = next(
                    p
                    for parameter, p in predictions[mode]
                    if parameter == chosen["parameter"]
                )
                item["prediction_native"] = p.tolist()
            results[f"{mode}/{family}"] = item
        # Preserve all failures/configuration attempts, including modes that never fit.
        for mode in MODES:
            if f"{mode}/{family}" not in results:
                results[f"{mode}/{family}"] = dict(
                    unavailable="history_control_not_a_shared_sensor_learner"
                    if isinstance(configs[0], dict)
                    and configs[0].get("kind") == "history"
                    and mode != "personal"
                    else "no_successful_inner_config"
                )
        results[f"__attempts__/{family}"] = attempts
    return dict(audit=audit, results=results)


def evaluate_job(
    destination, fingerprint, track, profile, identity, person, data, spec, columns
):
    dest = Path(destination)
    if dest.exists() and json.loads(dest.read_text()).get("fingerprint") == fingerprint:
        return f"RESUMED {track} {profile} {identity}"
    start = time.monotonic()
    result = evaluate(person, data, spec, columns, registry())
    payload = dict(
        fingerprint=fingerprint,
        track=track,
        profile=profile,
        participant=identity,
        seconds=time.monotonic() - start,
        **result,
    )
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    temp.replace(dest)
    available = sum(
        "prediction_native" in v
        for k, v in result["results"].items()
        if not k.startswith("__")
    )
    return f"DONE {track} {profile} {identity}: {available} strategy/method predictions {payload['seconds']:.1f}s donors {result['audit']['outer_donor_sessions']}"


def run(args):
    data, schema = read_package(args.dataset)
    models = registry()
    spec = schema["tracks"][args.track]
    cohort = long_history(data, args.track)
    if cohort.empty:
        raise ValueError("No long-history eligible cohort")
    versions = {
        p: metadata.version(p)
        for p in [
            "numpy",
            "pandas",
            "scipy",
            "scikit-learn",
            "catboost",
            "xgboost-cpu",
            "lightgbm",
            "pygam",
            "interpret-core",
            "river",
        ]
    }
    files = [
        Path(__file__),
        Path(__file__).with_name("benchmark_fatigue_suite.py"),
        Path(__file__).with_name("benchmark_fatigue_extended.py"),
        Path(__file__).with_name("fatigue_dataset.py"),
        Path(args.dataset) / "observations.csv",
        Path(args.dataset) / "schema.json",
    ]
    fingerprint = hashlib.sha256(
        b"".join(p.read_bytes() for p in files)
        + json.dumps(versions, sort_keys=True).encode()
    ).hexdigest()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    provenance = dict(
        fingerprint=fingerprint,
        versions=versions,
        minimum_sessions=MIN_SESSIONS,
        families={k: [str(c) for c in v] for k, v in models.items()},
        profiles=spec["feature_profiles"],
        cohort_people=cohort.participant_id.nunique(),
        cohort_sessions=cohort.session_id.nunique(),
        cohort_reports=len(cohort),
        dataset=str(args.dataset),
        protocol="frozen whole-session known-person outer tests; inner-only tuning; shared base excludes target; all donors are non-outer-test and dated before target evaluation cutoff",
    )
    (out / f"provenance-{args.track}.json").write_text(json.dumps(provenance, indent=2))
    jobs = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        for profile, columns in spec["feature_profiles"].items():
            for identity, person in cohort.groupby("participant_id"):
                dest = (
                    out
                    / "checkpoints"
                    / args.track
                    / profile
                    / f"{identity.replace('/', '_')}.json"
                )
                dest.parent.mkdir(parents=True, exist_ok=True)
                jobs.append(
                    executor.submit(
                        evaluate_job,
                        str(dest),
                        fingerprint,
                        args.track,
                        profile,
                        identity,
                        person,
                        data,
                        spec,
                        columns,
                    )
                )
        for job in as_completed(jobs):
            print(job.result(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATA))
    parser.add_argument("--output", default=str(OUT))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--track",
        required=True,
        choices=[
            "soccermon_session_rpe",
            "pmdata_daily_wellness",
            "luo_daily_fatigue_vas",
        ],
    )
    run(parser.parse_args())
