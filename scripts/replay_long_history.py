"""Predict, reveal genuine answers, then update; choices fixed by inner validation."""

import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_fatigue_suite import DEFAULT_DATA
from benchmark_shared_personal import (
    OUT,
    donors_before,
    fit_modes,
    long_history,
    ordered,
    registry,
)
from fatigue_dataset import read_package, score_frame


def replay_person(plan, person, data, spec, fingerprint):
    track = plan["track"]
    profile = plan["profile"]
    identity = person.participant_id.iloc[0]
    dest = (
        OUT
        / "continuous-checkpoints"
        / track
        / profile
        / f"{identity.replace('/', '_')}.json"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and json.loads(dest.read_text()).get("fingerprint") == fingerprint:
        return f"RESUMED {identity}"
    columns = spec["feature_profiles"][profile]
    models = registry()
    chosen = plan["config_by_person"][identity]
    template = models[plan["family"]][chosen["config"]]
    own = ordered(person.loc[person.split.eq("train")])
    tail = ordered(person.loc[person.split.eq("test")])
    groups = list(tail.groupby("session_id", sort=False))
    methods = {
        "earlier_inner_selected": (template, plan["mode"], chosen["parameter"]),
        "personal_current_rf": (models["random_forest_current"][0], "personal", None),
        "personal_mean": (models["mean"][0], "personal", None),
    }
    predictions = []
    audits = []
    start = time.monotonic()
    for session, truth in groups:
        query = truth.copy()
        query["target_native"] = np.nan  # Withhold answers explicitly.
        cutoff = truth.session_order_start.min()
        donors = donors_before(data, track, identity, cutoff)
        if not own.session_order_end.max() < cutoff:
            raise ValueError("Own future-session leakage")
        cache = {}
        for name, (candidate, mode, parameter) in methods.items():
            key = (str(candidate), mode, parameter)
            if key not in cache:
                out, info = fit_modes(
                    candidate, own, query, donors, columns, spec, requested={mode}
                )
                if mode not in out:
                    raise ValueError(f"Unavailable replay method {name}: {info}")
                cache[key] = (
                    next(p for value, p in out[mode] if value == parameter),
                    info,
                )
            p, info = cache[key]
            for sample, pred in zip(truth.sample_id, p, strict=True):
                predictions.append(
                    dict(sample_id=sample, prediction_native=float(pred), method=name)
                )
            warnings = [w for fit in info.values() for w in fit.get("warnings", [])]
            audits.append(
                dict(
                    method=name,
                    session_id=session,
                    cutoff=cutoff,
                    own_rows=len(own),
                    own_sessions=own.session_id.nunique(),
                    own_latest_end=own.session_order_end.max(),
                    donor_rows=len(donors),
                    donor_sessions=donors.session_id.nunique(),
                    donor_people=donors.participant_id.nunique(),
                    donor_latest_end=donors.session_order_end.max(),
                    own_ids_sha256=hashlib.sha256(
                        "\n".join(own.sample_id).encode()
                    ).hexdigest(),
                    donor_ids_sha256=hashlib.sha256(
                        "\n".join(donors.sample_id).encode()
                    ).hexdigest(),
                    warnings=warnings,
                )
            )
        # Only after every forecast for this complete session is recorded, reveal it.
        own = ordered(pd.concat([own, truth], ignore_index=True))
    payload = dict(
        fingerprint=fingerprint,
        track=track,
        profile=profile,
        participant=identity,
        selection=plan,
        initial_training_ids=person.loc[person.split.eq("train"), "sample_id"].tolist(),
        test_ids=tail.sample_id.tolist(),
        predictions=predictions,
        audit=audits,
        seconds=time.monotonic() - start,
    )
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    tmp.replace(dest)
    return f"DONE continuous {track} {identity}: {len(tail)} reports {payload['seconds']:.1f}s"


def run(args):
    data, schema = read_package(DEFAULT_DATA)
    plans = json.loads((OUT / "continuous-plan.json").read_text())
    plans = [p for p in plans if args.track is None or p["track"] == args.track]
    sources = [
        Path(__file__),
        Path(__file__).with_name("benchmark_shared_personal.py"),
        Path(__file__).with_name("benchmark_fatigue_suite.py"),
        Path(DEFAULT_DATA) / "observations.csv",
    ]
    base_fingerprint = hashlib.sha256(
        b"".join(p.read_bytes() for p in sources)
    ).hexdigest()
    jobs = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for plan in plans:
            fingerprint = hashlib.sha256(
                (base_fingerprint + json.dumps(plan, sort_keys=True)).encode()
            ).hexdigest()
            local = long_history(data, plan["track"])
            for person, group in local.groupby("participant_id"):
                jobs.append(
                    pool.submit(
                        replay_person,
                        plan,
                        group,
                        data,
                        schema["tracks"][plan["track"]],
                        fingerprint,
                    )
                )
        for job in as_completed(jobs):
            print(job.result(), flush=True)
    if args.track is not None:
        return
    indexed = data.set_index("sample_id", drop=False)
    results = []
    all_records = []
    for plan in plans:
        track = plan["track"]
        spec = schema["tracks"][track]
        checkpoints = [
            json.loads(p.read_text())
            for p in (OUT / "continuous-checkpoints" / track / plan["profile"]).glob(
                "*.json"
            )
        ]
        if {c["participant"] for c in checkpoints} != set(
            long_history(data, track).participant_id
        ):
            raise ValueError("Incomplete continuous people")
        expected = set(
            long_history(data, track).loc[lambda d: d.split.eq("test"), "sample_id"]
        )
        for method in [
            "earlier_inner_selected",
            "personal_current_rf",
            "personal_mean",
        ]:
            records = [
                r
                for c in checkpoints
                for r in c["predictions"]
                if r["method"] == method
            ]
            if (
                len(records) != len(expected)
                or set(r["sample_id"] for r in records) != expected
            ):
                raise ValueError("Incomplete replay coverage")
            s = score_frame(
                indexed.loc[[r["sample_id"] for r in records]],
                [r["prediction_native"] for r in records],
                spec,
            )
            results.append(
                dict(
                    track=track,
                    profile=plan["profile"],
                    method=method,
                    selected_mode=plan["mode"],
                    selected_family=plan["family"],
                    **s,
                )
            )
            all_records.extend(
                dict(track=track, profile=plan["profile"], **r) for r in records
            )
    pd.DataFrame(all_records).to_csv(OUT / "continuous-predictions.csv", index=False)
    (OUT / "continuous-metrics.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )
    pd.DataFrame(
        [{k: v for k, v in r.items() if k != "per_person"} for r in results]
    ).to_csv(OUT / "continuous-leaderboard.csv", index=False)
    print(
        json.dumps(
            [
                {
                    k: r[k]
                    for k in [
                        "track",
                        "method",
                        "mae_scale_points_0_10",
                        "rmse_scale_points_0_10",
                    ]
                }
                for r in results
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--track")
    run(parser.parse_args())
