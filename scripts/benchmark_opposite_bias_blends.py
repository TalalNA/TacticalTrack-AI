"""Test earlier-identified over/under predictors without manufacturing bias.

Reuse verified earlier component forecasts and later component caches from the
cross-family experiment; fit only missing selected components. No serving writes.
"""

import argparse
import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_blend_sensitivity import assert_earlier, ordered, weights
from benchmark_multi_algorithm_blends import component_forecasts
from fatigue_dataset import read_package, score_frame
from report_blend_sensitivity import independent_metrics

ROOT = Path(__file__).resolve().parents[1]
TRACK = "soccermon_session_rpe"
FRACTIONS = (0.1, 0.25, 0.5, 0.75, 0.9)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def key(trial):
    return json.dumps([trial["family"], trial["parameters"]], sort_keys=True)


def mean_stats(error, w):
    error, w = np.asarray(error, float), np.asarray(w, float)
    if (
        error.ndim != 1
        or error.shape != w.shape
        or not np.isfinite(error).all()
        or not np.isfinite(w).all()
        or (w <= 0).any()
    ):
        raise ValueError("Expected aligned finite errors and positive weights")
    return {
        "bias": float(np.average(error, weights=w)),
        "mae": float(np.average(abs(error), weights=w)),
        "mse": float(np.average(error**2, weights=w)),
        "over_fraction": float(np.average(error > 0, weights=w)),
        "under_fraction": float(np.average(error < 0, weights=w)),
    }


def direction(stats):
    # Mean error alone does not mean a model is above/below most reports.
    if stats["bias"] > 0 and stats["over_fraction"] > 0.5:
        return "over"
    if stats["bias"] < 0 and stats["under_fraction"] > 0.5:
        return "under"
    return "neither"


def cancellation_weight(above_bias, below_bias):
    if not (
        np.isfinite(above_bias)
        and np.isfinite(below_bias)
        and above_bias > 0 > below_bias
    ):
        raise ValueError("Bias cancellation requires genuine opposite signed means")
    return float(-below_bias / (above_bias - below_bias))


def contexts(tunings, source):
    result = []
    for tuning in tunings:
        q = source.loc[tuning["validation_ids"]]
        if (
            not q.split.eq("train").all()
            or not q.participant_id.eq(tuning["participant"]).all()
        ):
            raise ValueError(
                "Selection may only use this player's earlier validation rows"
            )
        for fold in tuning["folds"]:
            t, v = source.loc[fold["training_ids"]], source.loc[fold["validation_ids"]]
            assert_earlier(t, v)
        w = weights(q)
        # Each person's complete validation set contributes equal total weight.
        w = w / w.sum() / len(tunings)
        truth = q.target_native.to_numpy(float)
        predictions = {
            key(t): np.asarray(t["prediction"], float) for t in tuning["trials"]
        }
        if any(
            p.shape != truth.shape
            or not np.isfinite(p).all()
            or ((p < 0) | (p > 10)).any()
            for p in predictions.values()
        ):
            raise ValueError("Invalid saved earlier component predictions")
        result.append(
            {
                "participant": tuning["participant"],
                "truth": truth,
                "weights": w,
                "predictions": predictions,
            }
        )
    if not result or any(
        set(c["predictions"]) != set(result[0]["predictions"]) for c in result
    ):
        raise ValueError("Candidates must share every player's validation coverage")
    return result


def screen(context):
    result = {}
    w = np.concatenate([c["weights"] for c in context])
    for model_key in context[0]["predictions"]:
        error = np.concatenate(
            [c["predictions"][model_key] - c["truth"] for c in context]
        )
        stats = mean_stats(error, w)
        result[model_key] = {**stats, "direction": direction(stats)}
    return result


def pair_metrics(context, over, under, fraction):
    if not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("Both components must contribute to the blend")
    a = np.concatenate([c["predictions"][over] - c["truth"] for c in context])
    b = np.concatenate([c["predictions"][under] - c["truth"] for c in context])
    w = np.concatenate([c["weights"] for c in context])
    stats = mean_stats(fraction * a + (1 - fraction) * b, w)
    covariance = np.average(a * b, weights=w) - np.average(a, weights=w) * np.average(
        b, weights=w
    )
    variance_a = np.average((a - np.average(a, weights=w)) ** 2, weights=w)
    variance_b = np.average((b - np.average(b, weights=w)) ** 2, weights=w)
    stats.update(
        opposite_side_error_fraction=float(np.average(a * b < 0, weights=w)),
        error_correlation=float(covariance / np.sqrt(variance_a * variance_b))
        if min(variance_a, variance_b) > 1e-15
        else None,
    )
    return {"over": over, "under": under, "weight_over": fraction, **stats}


def select(context):
    stats = screen(context)
    above = [k for k, s in stats.items() if s["direction"] == "over"]
    below = [k for k, s in stats.items() if s["direction"] == "under"]
    trials = []
    for over, under in itertools.product(above, below):
        if json.loads(over)[0] == json.loads(under)[0]:
            continue
        for fraction in FRACTIONS:
            trials.append(
                {"method": "grid", **pair_metrics(context, over, under, fraction)}
            )
        fraction = cancellation_weight(stats[over]["bias"], stats[under]["bias"])
        trials.append(
            {
                "method": "cancel_earlier_bias",
                **pair_metrics(context, over, under, fraction),
            }
        )
    choices = {}
    for label, predicate in (
        ("equal", lambda t: t["method"] == "grid" and t["weight_over"] == 0.5),
        ("tuned_mae", lambda t: t["method"] == "grid"),
        ("cancel_bias", lambda t: t["method"] == "cancel_earlier_bias"),
    ):
        eligible = [t for t in trials if predicate(t)]
        choices[label] = (
            min(
                eligible,
                key=lambda t: (
                    t["mae"],
                    t["mse"],
                    t["over"],
                    t["under"],
                    t["weight_over"],
                ),
            )
            if eligible
            else None
        )
    return {
        "component_stats": stats,
        "trials": trials,
        "choices": choices,
        "over_candidates": len(above),
        "under_candidates": len(below),
        "qualifying_pairs": len(trials) // (len(FRACTIONS) + 1),
    }


def replay(person, global_selection, personal_selection, cached, references, columns):
    history, later = (
        ordered(person.loc[person.split.eq("train")]),
        ordered(person.loc[person.split.eq("test")]),
    )
    plans = {
        **{
            f"global_{name}": value
            for name, value in global_selection["choices"].items()
        },
        **{
            f"personal_{name}": value
            for name, value in personal_selection["choices"].items()
        },
    }
    needed = set(
        k
        for choice in plans.values()
        if choice
        for k in (choice["over"], choice["under"])
    )
    cache = {
        (r["sample_id"], r["component_key"]): r["prediction"]
        for r in cached["component_forecasts"]
    }
    reference = references.set_index(["policy", "sample_id"]).prediction_native
    rows, audit, used_components = [], [], []
    fit_count = 0
    sessions = list(later.groupby("session_id", sort=False))
    if len(cached["audit"]) != len(sessions):
        raise ValueError("Saved cache uses different later sessions")
    for (session_id, answer), prior in zip(sessions, cached["audit"], strict=True):
        assert_earlier(history, answer)
        if (
            prior["training_ids"] != history.sample_id.tolist()
            or prior["forecast_ids"] != answer.sample_id.tolist()
        ):
            raise ValueError("Saved component cache has a different training history")
        missing = [
            k for k in needed if any((sid, k) not in cache for sid in answer.sample_id)
        ]
        if missing:
            requested = [tuple(json.loads(k)) for k in sorted(missing)]
            values = component_forecasts(history, answer, columns, requested)
            for k, p in values.items():
                cache.update(
                    {
                        (sid, k): float(value)
                        for sid, value in zip(answer.sample_id, p, strict=True)
                    }
                )
            fit_count += len(values)
        for model_key in sorted(needed):
            for sid in answer.sample_id:
                used_components.append(
                    {
                        "sample_id": sid,
                        "component_key": model_key,
                        "prediction": cache[sid, model_key],
                    }
                )
        for sid in answer.sample_id:
            for name, choice in plans.items():
                value = (
                    (
                        choice["weight_over"] * cache[sid, choice["over"]]
                        + (1 - choice["weight_over"]) * cache[sid, choice["under"]]
                    )
                    if choice
                    else float(reference.loc["current_rf_svr", sid])
                )
                rows.append(
                    {
                        "policy": name,
                        "sample_id": sid,
                        "prediction_native": float(value),
                        "fallback_no_qualifying_pair": choice is None,
                    }
                )
            for ref, name in (
                ("current_rf_svr", "current_rf_svr"),
                ("global_best_triple", "prior_selected_triple"),
            ):
                rows.append(
                    {
                        "policy": name,
                        "sample_id": sid,
                        "prediction_native": float(reference.loc[ref, sid]),
                        "fallback_no_qualifying_pair": False,
                    }
                )
        audit.append(
            {
                "session_id": session_id,
                "training_ids": history.sample_id.tolist(),
                "forecast_ids": answer.sample_id.tolist(),
                "latest_training_answer": str(history.report_order.max()),
                "forecast_start": str(answer.session_order_start.min()),
            }
        )
        history = pd.concat([history, answer], ignore_index=True)
    return {
        "participant": str(person.participant_id.iloc[0]),
        "forecasts": rows,
        "component_forecasts": used_components,
        "audit": audit,
        "new_component_fits": fit_count,
    }


def write_report(output, scores, selection, personal, component_later):
    lines = [
        "# Blending predictors with opposite earlier bias",
        "",
        "Recorded whole-session exertion: five people and the same 136 reused later sessions. This does not validate current-fatigue prediction. No serving model or measured store is changed.",
        "",
        "An overpredictor must have both positive mean error and more than 50% above-answer forecasts on earlier validation. An underpredictor must have negative mean error and more than 50% below-answer forecasts. All 23 previously fitted component settings are eligible; pairs must use different algorithm families. Identification and weight selection use only the original earlier folds, before the common outer cutoff. No artificial offsets or relabeled targets create the bias.",
        "",
        "Three policies: equal 50/50; minimum earlier MAE among 10/25/50/75/90% overpredictor weights; and analytic cancellation of earlier mean bias, with the pair chosen by earlier MAE. The cancellation weight is -below_bias / (above_bias - below_bias). Choices are frozen during later prediction/reveal/refit. Missing qualifying personal pairs explicitly fall back to the existing RF/SVR control, preserving identical test coverage.",
        "",
        "| Policy | Later MAE /10 | RMSE /10 | Bias | Within one point | High-report underestimate >1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, score in sorted(
        scores.items(), key=lambda item: item[1]["mae_scale_points_0_10"]
    ):
        high = score["high_report_underestimated_over_one_scale_point_fraction"]
        text = "unavailable" if high is None else f"{high:.1%}"
        lines.append(
            f"| {name} | {score['mae_scale_points_0_10']:.6f} | {score['rmse_scale_points_0_10']:.6f} | {score['bias_scale_points_0_10']:+.6f} | {score['within_one_scale_point_fraction']:.1%} | {text} |"
        )
    lines += ["", "## Global choices made before later outcomes", ""]
    for name, choice in selection["choices"].items():
        if not choice:
            lines.append(f"- {name}: unavailable; no qualifying pair.")
            continue
        a, b = json.loads(choice["over"]), json.loads(choice["under"])
        lines.append(
            f"- {name}: {choice['weight_over']:.3%} {a[0]} `{a[1]}` + {1 - choice['weight_over']:.3%} {b[0]} `{b[1]}`. Earlier bias {choice['bias']:+.6f}; earlier MAE {choice['mae']:.6f}; opposite-side errors {choice['opposite_side_error_fraction']:.1%}; error correlation {choice['error_correlation']}."
        )
    lines += [
        "",
        "## Per-player availability",
        "",
        "| Player suffix | Above candidates | Below candidates | Qualifying pairs |",
        "|---|---:|---:|---:|",
    ]
    for player, s in sorted(personal.items()):
        lines.append(
            f"| {player[-8:]} | {s['over_candidates']} | {s['under_candidates']} | {s['qualifying_pairs']} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "Opposite average biases do not imply opposite errors on each recording. A model can be slightly high on average but have large errors in the same direction as the low-biased model. Averaging can remove mean bias without removing variance or absolute error. Bias direction can also change between earlier and later periods. A numerically near-zero earlier bias is not evidence of a stable overpredictor.",
        "",
        "component-bias-earlier.csv and component-bias-later.csv show actual direction, over/under fractions and errors. selection.json preserves every earlier pair/weight score. Later component-bias summaries are diagnostic only; they do not select the policies. Players lacking an opposite pair were not assigned a fabricated predictor. Predictions, histories, component values and per-player metrics are retained for audit.",
        "",
        "The data and test period have already been explored repeatedly. Only five independent players contribute evidence. Chronology is based on source dates, not independently verified sensor/report availability. Serving artifacts, measured labels and live services were untouched.",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / "reports/multi-algorithm-blends-2026-12-02",
    )
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data/benchmarks/fatigue-suite-v2"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/opposite-bias-blends-2026-12-02"
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1 or (args.output.exists() and any(args.output.iterdir())):
        parser.error("Use positive workers and an empty output directory")
    manifest = json.loads((args.source / "sha256sums.json").read_text())
    for name, expected in manifest.items():
        if hashlib.sha256((args.source / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Previous result checksum differs: {name}")
    provenance = json.loads((args.source / "provenance.json").read_text())
    for name, expected in provenance["sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Previous evaluated source/data differs: {name}")
    data, schema = read_package(args.dataset)
    data = data.loc[data.track_id.eq(TRACK) & data.benchmark_eligible].copy()
    for column in ("session_order_start", "session_order_end", "report_order"):
        data[column] = pd.to_datetime(data[column], utc=True)
    indexed, spec = data.set_index("sample_id", drop=False), schema["tracks"][TRACK]
    tuned = [
        json.loads(p.read_text())
        for p in sorted((args.source / "tuning-checkpoints").glob("*.json"))
    ]
    cutoff = pd.Timestamp(provenance["common_selection_cutoff"])
    if cutoff != data.loc[data.split.eq("test"), "session_order_start"].min():
        raise ValueError("Wrong common selection cutoff")
    for t in tuned:
        q = indexed.loc[t["validation_ids"]]
        if q.session_order_end.max() >= cutoff or q.report_order.max() >= cutoff:
            raise ValueError("Earlier forecasts reach the common outer period")
    global_selection = select(contexts(tuned, indexed))
    personal = {t["participant"]: select(contexts([t], indexed)) for t in tuned}
    args.output.mkdir(parents=True, exist_ok=True)
    dump(
        args.output / "selection.json",
        {"global": global_selection, "personal": personal},
    )
    paths = [
        Path(__file__),
        args.source / "sha256sums.json",
        args.source / "provenance.json",
        args.dataset / "observations.csv",
        args.dataset / "schema.json",
    ]
    dump(
        args.output / "provenance.json",
        {
            "target": spec["native_scale_name"],
            "source_run": str(args.source),
            "common_selection_cutoff": cutoff,
            "new_independent_validation": False,
            "current_fatigue_validated": False,
            "serving_models_changed": False,
            "measured_store_modified": False,
            "sha256": {
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in paths
            },
        },
    )
    early_rows = [
        {"scope": scope, "component_key": k, **s}
        for scope, selected in [("global", global_selection), *personal.items()]
        for k, s in selected["component_stats"].items()
    ]
    pd.DataFrame(early_rows).to_csv(
        args.output / "component-bias-earlier.csv", index=False
    )
    print(
        f"Global: {global_selection['over_candidates']} above / {global_selection['under_candidates']} below; {global_selection['qualifying_pairs']} qualifying pairs",
        flush=True,
    )
    for person, s in personal.items():
        print(
            f"Player {person[-8:]}: {s['qualifying_pairs']} qualifying pairs",
            flush=True,
        )
    references = pd.read_csv(args.source / "predictions.csv")
    cached = {
        t["participant"]: t
        for t in (
            json.loads(p.read_text())
            for p in (args.source / "replay-checkpoints").glob("*.json")
        )
    }
    output = []
    checkpoints = args.output / "replay-checkpoints"
    checkpoints.mkdir()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(
                replay,
                p,
                global_selection,
                personal[name],
                cached[name],
                references,
                provenance["feature_names"],
            )
            for name, p in data.groupby("participant_id", sort=True)
        ]
        for job in as_completed(jobs):
            result = job.result()
            output.append(result)
            dump(
                checkpoints
                / (
                    hashlib.sha256(result["participant"].encode()).hexdigest()[:16]
                    + ".json"
                ),
                result,
            )
            print(
                f"Bias-pair replay: {len(output)}/{len(jobs)} players complete",
                flush=True,
            )
    forecasts = pd.DataFrame(
        [row for r in output for row in r["forecasts"]]
    ).sort_values(["policy", "sample_id"])
    expected = set(data.loc[data.split.eq("test"), "sample_id"])
    scores, metric_count = {}, 0
    for policy, part in forecasts.groupby("policy"):
        if part.sample_id.duplicated().any() or set(part.sample_id) != expected:
            raise ValueError("Policies must cover the same later sessions")
        scores[policy] = score_frame(
            indexed.loc[part.sample_id], part.prediction_native.to_numpy(), spec
        )
        for metric, value in independent_metrics(
            indexed.loc[part.sample_id], part.prediction_native.to_numpy()
        ).items():
            actual = scores[policy][metric]
            if (value is None and actual is not None) or (
                value is not None and not np.isclose(value, actual, atol=1e-12, rtol=0)
            ):
                raise ValueError("Independent later metric mismatch")
            metric_count += 1
    components = pd.DataFrame(
        [row for r in output for row in r["component_forecasts"]],
        columns=["sample_id", "component_key", "prediction"],
    )
    later_rows = []
    for model_key, part in components.groupby("component_key"):
        q = indexed.loc[part.sample_id]
        w = 1 / q.groupby(["participant_id", "session_id"]).sample_id.transform(
            "size"
        ).to_numpy(float)
        person_sessions = (
            q.groupby("participant_id").session_id.transform("nunique").to_numpy(float)
        )
        stats = mean_stats(
            part.prediction.to_numpy() - q.target_native.to_numpy(float),
            w / person_sessions,
        )
        later_rows.append(
            {
                "component_key": model_key,
                "participants": q.participant_id.nunique(),
                **stats,
                "direction": direction(stats),
            }
        )
    pd.DataFrame(later_rows).to_csv(
        args.output / "component-bias-later.csv", index=False
    )
    forecasts.to_csv(args.output / "predictions.csv", index=False)
    dump(args.output / "scores.json", scores)
    pd.DataFrame(
        [
            {"policy": name, **row}
            for name, s in scores.items()
            for row in s["per_person"]
        ]
    ).to_csv(args.output / "per-player.csv", index=False)
    dump(
        args.output / "verification.json",
        {
            "independently_recomputed_later_metrics": metric_count,
            "players": len(output),
            "reports_per_policy": len(expected),
            "new_component_fits": sum(r["new_component_fits"] for r in output),
            "personal_pair_unavailable_for_players": [
                p for p, s in personal.items() if not s["qualifying_pairs"]
            ],
            "all_source_result_checksums_match": True,
            "serving_models_changed": False,
        },
    )
    write_report(args.output, scores, global_selection, personal, later_rows)
    print(
        "LATER ERRORS "
        + json.dumps(
            {
                name: {
                    "mae": s["mae_scale_points_0_10"],
                    "bias": s["bias_scale_points_0_10"],
                }
                for name, s in scores.items()
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
