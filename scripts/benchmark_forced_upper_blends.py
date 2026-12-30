"""Deliberately high predictions paired with earlier-underpredicting models.

Offline recorded exertion only. Modify outputs or loss, never genuine labels.
All choices use earlier folds, before the common cutoff. No serving writes.
"""

import argparse
import hashlib
import json
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_blend_sensitivity import assert_earlier, inner_folds, ordered, weights
from benchmark_multi_algorithm_blends import component_forecasts
from benchmark_opposite_bias_blends import direction, mean_stats
from fatigue_dataset import read_package, score_frame
from report_blend_sensitivity import independent_metrics
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from tacticaltrack.fatigue_models import RandomForestSVRBlend, SessionScaler

ROOT = Path(__file__).resolve().parents[1]
OFFSETS = (0.25, 0.5, 1.0, 2.0)
QUANTILES = (0.65, 0.8, 0.9)
FRACTIONS = (0.1, 0.25, 0.5, 0.75, 0.9)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def component_key(family, parameters):
    return json.dumps([family, parameters], sort_keys=True)


def quantile_key(alpha):
    return component_key(
        "upper_quantile_gb",
        {
            "alpha": alpha,
            "n_estimators": 150,
            "max_depth": 2,
            "min_samples_leaf": 3,
            "learning_rate": 0.04,
        },
    )


def shifted(prediction, offset):
    prediction = np.asarray(prediction, float)
    if (
        prediction.ndim != 1
        or not np.isfinite(prediction).all()
        or ((prediction < 0) | (prediction > 10)).any()
        or not np.isfinite(offset)
        or offset < 0
    ):
        raise ValueError("A positive shift requires finite bounded component scores")
    return np.clip(prediction + offset, 0, 10)


def quantile_forecasts(training, query, columns, keys):
    assert_earlier(training, query)
    w = weights(training)
    scaler = SessionScaler().fit(training[columns], sample_weight=w)
    z, q = scaler.transform(training[columns]), scaler.transform(query[columns])
    output = {}
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for key in keys:
            family, parameters = json.loads(key)
            if family != "upper_quantile_gb" or not 0.5 < parameters["alpha"] < 1:
                raise ValueError("Expected an upper-quantile regressor")
            model = GradientBoostingRegressor(
                loss="quantile", random_state=42, **parameters
            )
            model.fit(z, training.target_native.to_numpy(float), sample_weight=w)
            output[key] = RandomForestSVRBlend._bounded_component(model, q)
    return output


def tune_upper(person, columns, cutoff, old_tuning):
    prefix = person.loc[
        person.split.eq("train")
        & (person.session_order_end < cutoff)
        & (person.report_order < cutoff)
    ]
    folds = inner_folds(prefix)
    ids = [sid for _, q in folds for sid in q.sample_id]
    if ids != old_tuning["validation_ids"]:
        raise ValueError("Upper and regular models must share identical earlier folds")
    keys = [quantile_key(alpha) for alpha in QUANTILES]
    predictions = [quantile_forecasts(t, q, columns, keys) for t, q in folds]
    trials = [
        {
            "family": "upper_quantile_gb",
            "parameters": json.loads(key)[1],
            "prediction": np.concatenate([p[key] for p in predictions]).tolist(),
        }
        for key in keys
    ]
    return {**old_tuning, "trials": [*old_tuning["trials"], *trials]}


def context(tunings, source):
    truth, w, predictions = [], [], {}
    for tuning in tunings:
        q = source.loc[tuning["validation_ids"]]
        if (
            not q.split.eq("train").all()
            or not q.participant_id.eq(tuning["participant"]).all()
        ):
            raise ValueError("Selection may use only earlier own-player validation")
        truth.extend(q.target_native.to_numpy(float))
        local = weights(q)
        w.extend(local / local.sum() / len(tunings))
        for trial in tuning["trials"]:
            key = component_key(trial["family"], trial["parameters"])
            p = np.asarray(trial["prediction"], float)
            if (
                p.shape != (len(q),)
                or not np.isfinite(p).all()
                or ((p < 0) | (p > 10)).any()
            ):
                raise ValueError("Invalid earlier predictions")
            predictions.setdefault(key, []).append(p)
    if any(len(parts) != len(tunings) for parts in predictions.values()):
        raise ValueError("Candidates need common earlier coverage")
    return {
        "truth": np.asarray(truth),
        "weights": np.asarray(w),
        "predictions": {
            key: np.concatenate(parts) for key, parts in predictions.items()
        },
    }


def select(context):
    truth, w, predictions = context["truth"], context["weights"], context["predictions"]
    regular = {
        key: p
        for key, p in predictions.items()
        if json.loads(key)[0] != "upper_quantile_gb"
    }
    under = {
        key: p
        for key, p in regular.items()
        if direction(mean_stats(p - truth, w)) == "under"
    }
    trials = []
    for key, p in predictions.items():
        quantile = json.loads(key)[0] == "upper_quantile_gb"
        for offset in (0.0,) if quantile else OFFSETS:
            upper = shifted(p, offset)
            stats = mean_stats(upper - truth, w)
            if direction(stats) != "over":
                continue
            for low_key, low in under.items():
                for fraction in FRACTIONS:
                    error = fraction * upper + (1 - fraction) * low - truth
                    trials.append(
                        {
                            "kind": "quantile" if quantile else "shift",
                            "upper": key,
                            "lower": low_key,
                            "offset": offset,
                            "upper_weight": fraction,
                            "same_regular_predictor": key == low_key,
                            "upper_earlier_bias": stats["bias"],
                            "upper_earlier_over_fraction": stats["over_fraction"],
                            **mean_stats(error, w),
                        }
                    )
    chosen = {}
    for name in ("shift", "quantile", "shift_same_predictor"):
        eligible = [
            t
            for t in trials
            if (
                t["kind"] == "quantile"
                if name == "quantile"
                else t["kind"] == "shift"
                and (name != "shift_same_predictor" or t["same_regular_predictor"])
            )
        ]
        chosen[name] = (
            min(
                eligible,
                key=lambda t: (
                    t["mae"],
                    t["mse"],
                    t["upper"],
                    t["lower"],
                    t["offset"],
                    t["upper_weight"],
                ),
            )
            if eligible
            else None
        )
    base_keys = {
        json.loads(key)[0]: key
        for key in regular
        if json.loads(key)[0] in {"random_forest", "linear_svr"}
    }
    baseline = (
        0.5 * regular[base_keys["random_forest"]]
        + 0.5 * regular[base_keys["linear_svr"]]
    )
    residual = truth - baseline
    order = np.argsort(residual)
    median = float(residual[order[np.searchsorted(np.cumsum(w[order]), w.sum() / 2)]])
    return {
        "choices": chosen,
        "regular_under_candidates": len(under),
        "trials": trials,
        "baseline_mean_correction": float(np.average(residual, weights=w)),
        "baseline_median_correction": median,
    }


def replay(person, columns, plans, caches, refs):
    history, later = (
        ordered(person.loc[person.split.eq("train")]),
        ordered(person.loc[person.split.eq("test")]),
    )
    needed = {
        key
        for choice in plans.values()
        if choice is not None and "upper" in choice
        for key in (choice["upper"], choice["lower"])
    }
    cache = {}
    for saved in caches:
        for row in saved["component_forecasts"]:
            key = (row["sample_id"], row["component_key"])
            if key in cache and not np.isclose(
                cache[key], row["prediction"], atol=1e-12, rtol=0
            ):
                raise ValueError("Previously cached component forecasts disagree")
            cache[key] = row["prediction"]
    reference = refs.set_index(["policy", "sample_id"]).prediction_native
    rows, components, audit, fits = [], [], [], 0
    sessions = list(later.groupby("session_id", sort=False))
    for position, (_, answer) in enumerate(sessions):
        assert_earlier(history, answer)
        for saved in caches:
            prior = saved["audit"][position]
            if (
                prior["training_ids"] != history.sample_id.tolist()
                or prior["forecast_ids"] != answer.sample_id.tolist()
            ):
                raise ValueError("Cached training histories differ")
        missing = [
            key
            for key in needed
            if any((sid, key) not in cache for sid in answer.sample_id)
        ]
        ordinary = [
            tuple(json.loads(key))
            for key in missing
            if json.loads(key)[0] != "upper_quantile_gb"
        ]
        upper_keys = [
            key for key in missing if json.loads(key)[0] == "upper_quantile_gb"
        ]
        fitted = (
            component_forecasts(history, answer, columns, ordinary) if ordinary else {}
        )
        if upper_keys:
            fitted.update(quantile_forecasts(history, answer, columns, upper_keys))
        for key, p in fitted.items():
            cache.update(
                {
                    (sid, key): float(value)
                    for sid, value in zip(answer.sample_id, p, strict=True)
                }
            )
        fits += len(fitted)
        for sid in answer.sample_id:
            for key in sorted(needed):
                components.append(
                    {
                        "sample_id": sid,
                        "component_key": key,
                        "prediction": cache[sid, key],
                    }
                )
            current = float(reference.loc["current_rf_svr", sid])
            for name, plan in plans.items():
                if name.endswith("_correction"):
                    value = float(np.clip(current + plan["correction"], 0, 10))
                elif plan is None:
                    value = current
                else:
                    high = float(
                        shifted([cache[sid, plan["upper"]]], plan["offset"])[0]
                    )
                    value = (
                        plan["upper_weight"] * high
                        + (1 - plan["upper_weight"]) * cache[sid, plan["lower"]]
                    )
                rows.append(
                    {
                        "policy": name,
                        "sample_id": sid,
                        "prediction_native": value,
                        "fallback_no_qualifying_pair": plan is None,
                    }
                )
            for policy in (
                "current_rf_svr",
                "prior_selected_triple",
                "prior_opposite_personal",
            ):
                rows.append(
                    {
                        "policy": policy,
                        "sample_id": sid,
                        "prediction_native": float(reference.loc[policy, sid]),
                        "fallback_no_qualifying_pair": False,
                    }
                )
        audit.append(
            {
                "training_ids": history.sample_id.tolist(),
                "forecast_ids": answer.sample_id.tolist(),
                "training_latest_answer": str(history.report_order.max()),
                "forecast_start": str(answer.session_order_start.min()),
            }
        )
        history = pd.concat([history, answer], ignore_index=True)
    return {
        "participant": str(person.participant_id.iloc[0]),
        "forecasts": rows,
        "component_forecasts": components,
        "audit": audit,
        "new_component_fits": fits,
    }


def jobs(function, values, workers, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(function, *args) for args in values]
        for future in as_completed(futures):
            result = future.result()
            filename = (
                hashlib.sha256(result["participant"].encode()).hexdigest()[:16]
                + ".json"
            )
            dump(folder / filename, result)
            results.append(result)
            print(f"{name}: {len(results)}/{len(futures)} players complete", flush=True)
    return sorted(results, key=lambda r: r["participant"])


def check_source(folder):
    manifest = json.loads((folder / "sha256sums.json").read_text())
    for relative, expected in manifest.items():
        if hashlib.sha256((folder / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Previous result changed: {folder / relative}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/forced-upper-blends-2026-12-02"
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1 or (args.output.exists() and any(args.output.iterdir())):
        parser.error("Use positive workers and an empty output directory")
    multi = ROOT / "reports/multi-algorithm-blends-2026-12-02"
    opposite = ROOT / "reports/opposite-bias-blends-2026-12-02"
    for folder in (multi, opposite):
        check_source(folder)
        for name, expected in json.loads((folder / "provenance.json").read_text())[
            "sha256"
        ].items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Previous source or data changed: {name}")
    data_root = ROOT / "data/benchmarks/fatigue-suite-v2"
    data, schema = read_package(data_root)
    spec = schema["tracks"]["soccermon_session_rpe"]
    data = data.loc[
        data.track_id.eq("soccermon_session_rpe") & data.benchmark_eligible
    ].copy()
    for column in ("session_order_start", "session_order_end", "report_order"):
        data[column] = pd.to_datetime(data[column], utc=True)
    source = data.set_index("sample_id", drop=False)
    cutoff = data.loc[data.split.eq("test"), "session_order_start"].min()
    columns = spec["feature_profiles"]["motion"]
    people = {
        name: person for name, person in data.groupby("participant_id", sort=True)
    }
    old = {
        r["participant"]: r
        for r in (
            json.loads(p.read_text())
            for p in (multi / "tuning-checkpoints").glob("*.json")
        )
    }
    args.output.mkdir(parents=True, exist_ok=True)
    paths = [
        Path(__file__),
        ROOT / "scripts/benchmark_multi_algorithm_blends.py",
        ROOT / "scripts/benchmark_opposite_bias_blends.py",
        ROOT / "scripts/benchmark_blend_sensitivity.py",
        ROOT / "scripts/fatigue_dataset.py",
        ROOT / "src/tacticaltrack/fatigue_models.py",
        data_root / "observations.csv",
        data_root / "schema.json",
        multi / "sha256sums.json",
        opposite / "sha256sums.json",
    ]
    dump(
        args.output / "provenance.json",
        {
            "target": spec["native_scale_name"],
            "feature_names": columns,
            "common_selection_cutoff": cutoff,
            "offsets": OFFSETS,
            "quantiles": QUANTILES,
            "upper_weights": FRACTIONS,
            "selection": "All ordinary underpredictors and deliberately high branches must qualify on earlier folds; select by earlier MAE, globally or per person; freeze before outer replay",
            "label_changes": False,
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
    tuned = jobs(
        tune_upper,
        [(p, columns, cutoff, old[name]) for name, p in people.items()],
        args.workers,
        args.output / "tuning-checkpoints",
        "Upper-quantile fitting",
    )
    global_selection = select(context(tuned, source))
    personal = {}
    for t in tuned:
        personal[t["participant"]] = select(context([t], source))
        print(f"Earlier pair selection complete: {t['participant'][-8:]}", flush=True)
    dump(
        args.output / "selection.json",
        {"global": global_selection, "personal": personal},
    )
    plans = {}
    for person, selected in personal.items():
        plans[person] = {
            **{
                f"global_{name}": value
                for name, value in global_selection["choices"].items()
            },
            **{
                f"personal_{name}": value for name, value in selected["choices"].items()
            },
            "personal_mean_correction": {
                "correction": selected["baseline_mean_correction"]
            },
            "personal_median_correction": {
                "correction": selected["baseline_median_correction"]
            },
        }
    dump(args.output / "selected-recipes.json", plans)
    caches = [
        {
            r["participant"]: r
            for r in (
                json.loads(p.read_text())
                for p in (folder / "replay-checkpoints").glob("*.json")
            )
        }
        for folder in (multi, opposite)
    ]
    references = pd.read_csv(opposite / "predictions.csv")
    references = references.loc[
        references.policy.isin(
            ["current_rf_svr", "prior_selected_triple", "personal_tuned_mae"]
        )
    ].copy()
    references.loc[references.policy.eq("personal_tuned_mae"), "policy"] = (
        "prior_opposite_personal"
    )
    replayed = jobs(
        replay,
        [
            (p, columns, plans[name], [c[name] for c in caches], references)
            for name, p in people.items()
        ],
        args.workers,
        args.output / "replay-checkpoints",
        "Forced-upper replay",
    )
    forecasts = pd.DataFrame(
        [row for r in replayed for row in r["forecasts"]]
    ).sort_values(["policy", "sample_id"])
    expected = set(data.loc[data.split.eq("test"), "sample_id"])
    scores, checks = {}, 0
    for policy, part in forecasts.groupby("policy"):
        if part.sample_id.duplicated().any() or set(part.sample_id) != expected:
            raise ValueError("Policies need identical later-session coverage")
        scores[policy] = score_frame(
            source.loc[part.sample_id], part.prediction_native.to_numpy(), spec
        )
        for metric, value in independent_metrics(
            source.loc[part.sample_id], part.prediction_native.to_numpy()
        ).items():
            if value is not None and not np.isclose(
                value, scores[policy][metric], atol=1e-12, rtol=0
            ):
                raise ValueError("Independent aggregate metric mismatch")
            checks += 1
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
            "people": len(replayed),
            "reports_per_policy": len(expected),
            "independently_recomputed_aggregate_metrics": checks,
            "new_component_fits": sum(r["new_component_fits"] for r in replayed),
            "previous_result_checksums_verified": True,
        },
    )
    print(
        "LATER RESULTS "
        + json.dumps(
            {
                name: {
                    "mae": s["mae_scale_points_0_10"],
                    "bias": s["bias_scale_points_0_10"],
                    "high_underestimate": s[
                        "high_report_underestimated_over_one_scale_point_fraction"
                    ],
                }
                for name, s in scores.items()
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
