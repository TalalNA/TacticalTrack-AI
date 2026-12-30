"""Offline cross-family blends on reused session-exertion outcomes.

Choose component parameters and convex blend weights using only earlier
whole-session folds, before the common first outer date. Replay later sessions
predict/reveal/refit with frozen recipes. No serving artifacts or stores change.
"""

import argparse
import hashlib
import importlib.metadata as metadata
import itertools
import json
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_blend_sensitivity import (
    assert_earlier,
    fold_audit,
    inner_folds,
    ordered,
    validate_person,
    weights,
)
from fatigue_dataset import read_package, score_frame
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, ElasticNet, HuberRegressor, Ridge
from sklearn.svm import SVR, LinearSVR
from threadpoolctl import threadpool_limits

from tacticaltrack.fatigue_models import RandomForestSVRBlend, SessionScaler

ROOT = Path(__file__).resolve().parents[1]
TRACK = "soccermon_session_rpe"
PAIR_WEIGHTS = (0.1, 0.25, 0.5, 0.75, 0.9)
TRIPLE_WEIGHTS = (
    (1 / 3, 1 / 3, 1 / 3),
    *sorted(set(itertools.permutations((0.5, 0.25, 0.25)))),
    *sorted(set(itertools.permutations((0.6, 0.2, 0.2)))),
)


def registry():
    specs = {
        "random_forest": [{"n_estimators": 250, "max_depth": 2, "min_samples_leaf": 8}],
        "linear_svr": [{"C": 0.3, "epsilon": 0.05}],
        "ridge": [{"alpha": alpha} for alpha in (0.1, 4, 40)],
        "elastic_net": [{"alpha": alpha, "l1_ratio": 0.5} for alpha in (0.01, 0.1)],
        "bayesian_ridge": [{}],
        "huber": [{"alpha": alpha, "epsilon": 1.35} for alpha in (0.1, 4)],
        "rbf_svr": [{"C": c, "epsilon": 0.2, "gamma": "scale"} for c in (1, 4)],
        "extra_trees": [
            {"n_estimators": 250, "max_depth": depth, "min_samples_leaf": leaf}
            for depth, leaf in ((2, 8), (6, 3))
        ],
        "gradient_boosting": [
            {
                "n_estimators": 150,
                "max_depth": depth,
                "min_samples_leaf": 3,
                "learning_rate": 0.04,
            }
            for depth in (2, 3)
        ],
        "hist_gradient_boosting": [
            {
                "max_iter": 150,
                "max_leaf_nodes": leaves,
                "min_samples_leaf": 5,
                "l2_regularization": 5,
                "learning_rate": 0.04,
            }
            for leaves in (7, 15)
        ],
        "kernel_ridge": [
            {"alpha": alpha, "kernel": "rbf", "gamma": 0.1} for alpha in (1, 4)
        ],
    }
    unavailable = {}
    if find_spec("catboost"):
        specs["catboost"] = [
            {"iterations": 250, "depth": depth, "learning_rate": 0.04, "l2_leaf_reg": 5}
            for depth in (3, 4)
        ]
    else:
        unavailable["catboost"] = "not installed"
    if find_spec("xgboost"):
        specs["xgboost"] = [
            {
                "n_estimators": 250,
                "max_depth": 3,
                "learning_rate": 0.04,
                "reg_lambda": 5,
            }
        ]
    else:
        unavailable["xgboost"] = (
            "not installed; no dependency installation for this experiment"
        )
    if not find_spec("lightgbm"):
        unavailable["lightgbm"] = (
            "not installed; no dependency installation for this experiment"
        )
    return specs, unavailable


def make_model(family, parameters):
    fixed = {"random_state": 42}
    if family == "random_forest":
        return RandomForestRegressor(**parameters, **fixed, n_jobs=1)
    if family == "linear_svr":
        return LinearSVR(
            **parameters,
            **fixed,
            loss="squared_epsilon_insensitive",
            dual="auto",
            tol=1e-5,
            max_iter=50000,
        )
    if family == "ridge":
        return Ridge(**parameters)
    if family == "elastic_net":
        return ElasticNet(**parameters, **fixed, max_iter=50000, tol=1e-5)
    if family == "bayesian_ridge":
        return BayesianRidge(**parameters)
    if family == "huber":
        return HuberRegressor(**parameters, max_iter=5000, tol=1e-5)
    if family == "rbf_svr":
        return SVR(**parameters)
    if family == "extra_trees":
        return ExtraTreesRegressor(**parameters, **fixed, n_jobs=1)
    if family == "gradient_boosting":
        return GradientBoostingRegressor(**parameters, **fixed)
    if family == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            **parameters, **fixed, early_stopping=False
        )
    if family == "kernel_ridge":
        return KernelRidge(**parameters)
    if family == "catboost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            **parameters,
            random_seed=42,
            loss_function="RMSE",
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
    if family == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            **parameters,
            **fixed,
            objective="reg:squarederror",
            tree_method="hist",
            n_jobs=1,
            verbosity=0,
        )
    raise ValueError(f"Unsupported family: {family}")


def component_forecasts(training, query, columns, requested):
    """One training-only weighted scaler shared by every requested component."""
    assert_earlier(training, query)
    w = weights(training)
    scaler = SessionScaler().fit(training[columns], sample_weight=w)
    z, q = scaler.transform(training[columns]), scaler.transform(query[columns])
    y = training.target_native.to_numpy(float)
    result = {}
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for family, parameters in requested:
            key = component_key(family, parameters)
            if key in result:
                continue
            model = make_model(family, parameters).fit(z, y, sample_weight=w)
            result[key] = RandomForestSVRBlend._bounded_component(model, q)
    return result


def component_key(family, parameters):
    return json.dumps([family, parameters], sort_keys=True)


def candidates(families):
    values = [{family: 1.0} for family in families]
    for a, b in itertools.combinations(families, 2):
        values.extend({a: fraction, b: 1 - fraction} for fraction in PAIR_WEIGHTS)
    for group in itertools.combinations(families, 3):
        values.extend(
            dict(zip(group, proportions, strict=True)) for proportions in TRIPLE_WEIGHTS
        )
    values.append(dict.fromkeys(families, 1 / len(families)))
    # Exact duplicates for small registries need not be scored twice.
    return list({json.dumps(v, sort_keys=True): v for v in values}.values())


def blend(predictions, proportions):
    if not proportions or not np.isclose(
        sum(proportions.values()), 1, rtol=0, atol=1e-12
    ):
        raise ValueError("Blend weights must sum to one")
    parts = []
    for family, fraction in proportions.items():
        part = np.asarray(predictions[family], float)
        if (
            fraction <= 0
            or not np.isfinite(fraction)
            or part.ndim != 1
            or not np.isfinite(part).all()
            or ((part < 0) | (part > 10)).any()
        ):
            raise ValueError("Invalid weight or bounded component")
        if parts and part.shape != parts[0].shape:
            raise ValueError("Component prediction shapes differ")
        parts.append(fraction * part)
    return np.sum(parts, axis=0)


def tune_person(person, columns, specs, cutoff):
    prefix = person.loc[
        person.split.eq("train")
        & (person.session_order_end < cutoff)
        & (person.report_order < cutoff)
    ]
    folds = inner_folds(prefix)
    requested = [
        (family, parameters)
        for family, configs in specs.items()
        for parameters in configs
    ]
    pieces = [component_forecasts(t, q, columns, requested) for t, q in folds]
    validation = pd.concat([q for _, q in folds], ignore_index=True)
    truth, w = validation.target_native.to_numpy(float), weights(validation)
    trials = []
    for family, parameters in requested:
        p = np.concatenate([part[component_key(family, parameters)] for part in pieces])
        error = p - truth
        trials.append(
            {
                "family": family,
                "parameters": parameters,
                "prediction": p.tolist(),
                "mae": float(np.average(abs(error), weights=w)),
                "mse": float(np.average(error**2, weights=w)),
            }
        )
    return {
        "participant": str(person.participant_id.iloc[0]),
        "trials": trials,
        "validation_ids": validation.sample_id.tolist(),
        "folds": fold_audit(folds),
    }


def choose_components(tunings, specs):
    global_choices, personal_choices, table = {}, {}, []
    for family, configs in specs.items():
        rows = []
        for parameters in configs:
            trials = [
                next(
                    t
                    for t in result["trials"]
                    if component_key(t["family"], t["parameters"])
                    == component_key(family, parameters)
                )
                for result in tunings
            ]
            rows.append(
                {
                    "family": family,
                    "parameters": parameters,
                    "mae": float(np.mean([t["mae"] for t in trials])),
                    "mse": float(np.mean([t["mse"] for t in trials])),
                }
            )
        global_choices[family] = min(
            rows,
            key=lambda r: (r["mae"], r["mse"], component_key(family, r["parameters"])),
        )["parameters"]
        table.extend(rows)
    for result in tunings:
        personal_choices[result["participant"]] = {
            family: min(
                [t for t in result["trials"] if t["family"] == family],
                key=lambda t: (
                    t["mae"],
                    t["mse"],
                    component_key(family, t["parameters"]),
                ),
            )["parameters"]
            for family in specs
        }
    return global_choices, personal_choices, table


def blend_trials(result, choices, source, blend_candidates):
    validation = source.loc[result["validation_ids"]]
    truth, w = validation.target_native.to_numpy(float), weights(validation)
    predictions = {
        family: np.asarray(
            next(
                t
                for t in result["trials"]
                if component_key(t["family"], t["parameters"])
                == component_key(family, parameters)
            )["prediction"]
        )
        for family, parameters in choices.items()
    }
    trials = []
    for proportions in blend_candidates:
        error = blend(predictions, proportions) - truth
        trials.append(
            {
                "weights": proportions,
                "mae": float(np.average(abs(error), weights=w)),
                "mse": float(np.average(error**2, weights=w)),
            }
        )
    return trials


def best_trial(trials, size):
    eligible = (
        [t for t in trials if len(t["weights"]) == size]
        if size
        else [t for t in trials if len(t["weights"]) > 1]
    )
    if not eligible:
        raise ValueError("No blend of requested size")
    reference = {"random_forest": 0.5, "linear_svr": 0.5}
    return min(
        eligible,
        key=lambda t: (
            t["mae"],
            t["mse"],
            t["weights"] != reference,
            json.dumps(t["weights"], sort_keys=True),
        ),
    )


def select_plans(tunings, source, specs):
    global_components, personal_components, component_table = choose_components(
        tunings, specs
    )
    mixtures = candidates(list(specs))
    global_person_trials = [
        blend_trials(t, global_components, source, mixtures) for t in tunings
    ]
    global_trials = [
        {
            "weights": proportions,
            "mae": float(
                np.mean([values[i]["mae"] for values in global_person_trials])
            ),
            "mse": float(
                np.mean([values[i]["mse"] for values in global_person_trials])
            ),
        }
        for i, proportions in enumerate(mixtures)
    ]
    frozen = {}
    for size, name in ((1, "single"), (2, "pair"), (3, "triple"), (None, "blend")):
        frozen[f"global_best_{name}"] = {
            "components": global_components,
            **best_trial(global_trials, size),
        }
    plans, personal_logs = {}, {}
    for result in tunings:
        person = result["participant"]
        own_components = personal_components[person]
        own_trials = blend_trials(result, own_components, source, mixtures)
        plans[person] = dict(frozen)
        for size, name in ((1, "single"), (2, "pair"), (3, "triple"), (None, "blend")):
            plans[person][f"personal_best_{name}"] = {
                "components": own_components,
                **best_trial(own_trials, size),
            }
        personal_logs[person] = own_trials
    return (
        plans,
        global_components,
        {
            "component_trials": component_table,
            "global_blend_trials": global_trials,
            "personal_blend_trials": personal_logs,
        },
    )


def fixed_plans(families, components):
    plans = {
        "current_rf_svr": {
            "components": components,
            "weights": {"random_forest": 0.5, "linear_svr": 0.5},
        }
    }
    for family in families:
        plans[f"single:{family}"] = {"components": components, "weights": {family: 1.0}}
    for size in (2, 3):
        for group in itertools.combinations(families, size):
            plans[f"equal_{size}:" + "+".join(group)] = {
                "components": components,
                "weights": dict.fromkeys(group, 1 / size),
            }
    plans["equal_all"] = {
        "components": components,
        "weights": dict.fromkeys(families, 1 / len(families)),
    }
    return plans


def replay_person(person, columns, plans):
    history, later = (
        ordered(person.loc[person.split.eq("train")]),
        ordered(person.loc[person.split.eq("test")]),
    )
    records, component_rows, audit = [], [], []
    requested = [
        (family, plan["components"][family])
        for plan in plans.values()
        for family in plan["weights"]
    ]
    for _, answer in later.groupby("session_id", sort=False):
        predicted = component_forecasts(history, answer, columns, requested)
        for key, values in predicted.items():
            component_rows.extend(
                {"sample_id": sid, "component_key": key, "prediction": float(value)}
                for sid, value in zip(answer.sample_id, values, strict=True)
            )
        for name, plan in plans.items():
            parts = {
                family: predicted[component_key(family, plan["components"][family])]
                for family in plan["weights"]
            }
            values = blend(parts, plan["weights"])
            records.extend(
                {"policy": name, "sample_id": sid, "prediction_native": float(value)}
                for sid, value in zip(answer.sample_id, values, strict=True)
            )
        mean = float(np.average(history.target_native, weights=weights(history)))
        records.extend(
            {"policy": "historical_mean", "sample_id": sid, "prediction_native": mean}
            for sid in answer.sample_id
        )
        audit.append(
            {
                "forecast_ids": answer.sample_id.tolist(),
                "training_ids": history.sample_id.tolist(),
                "latest_training_end": str(history.session_order_end.max()),
                "latest_training_answer": str(history.report_order.max()),
                "forecast_start": str(answer.session_order_start.min()),
            }
        )
        history = pd.concat([history, answer], ignore_index=True)
    return {
        "participant": str(person.participant_id.iloc[0]),
        "forecasts": records,
        "component_forecasts": component_rows,
        "audit": audit,
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def run_jobs(function, args, workers, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(function, *values) for values in args]
        for job in as_completed(jobs):
            result = job.result()
            key = hashlib.sha256(result["participant"].encode()).hexdigest()[:16]
            write_json(folder / f"{key}.json", result)
            results.append(result)
            print(f"{name}: {len(results)}/{len(jobs)} players complete", flush=True)
    return sorted(results, key=lambda value: value["participant"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data/benchmarks/fatigue-suite-v2"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/multi-algorithm-blends-2026-12-02",
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1 or (args.output.exists() and any(args.output.iterdir())):
        parser.error("Use positive workers and an empty output directory")
    data, schema = read_package(args.dataset)
    spec = schema["tracks"][TRACK]
    data = data.loc[data.track_id.eq(TRACK) & data.benchmark_eligible].copy()
    for key in ("session_order_start", "session_order_end", "report_order"):
        data[key] = pd.to_datetime(data[key], utc=True, errors="raise")
    people = [
        ordered(person) for _, person in data.groupby("participant_id", sort=True)
    ]
    if not people:
        raise ValueError("No eligible recorded sessions")
    for person in people:
        validate_person(person)
    cutoff = data.loc[data.split.eq("test"), "session_order_start"].min()
    columns, (specs, unavailable) = spec["feature_profiles"]["motion"], registry()
    args.output.mkdir(parents=True, exist_ok=True)
    input_paths = [
        Path(__file__),
        ROOT / "scripts/benchmark_blend_sensitivity.py",
        ROOT / "scripts/fatigue_dataset.py",
        ROOT / "src/tacticaltrack/fatigue_models.py",
        args.dataset / "observations.csv",
        args.dataset / "schema.json",
    ]
    write_json(
        args.output / "provenance.json",
        {
            "target": spec["native_scale_name"],
            "feature_names": columns,
            "registry": specs,
            "unavailable_families": unavailable,
            "people": len(people),
            "later_reports": int(data.split.eq("test").sum()),
            "common_selection_cutoff": cutoff,
            "selection": "component parameters and pair/triple weights selected on three earlier whole-session blocks, globally or per person; all selection before common first outer date",
            "fixed_equal_blends": "all pairs and triples of globally earlier-selected component recipes; descriptive outer comparisons",
            "replay": "freeze recipe/weights, predict complete session, reveal genuine answer, refit components on own expanded history",
            "preprocessing": "same training-only session-weighted scaler; all declared measured features required; reject nonfinite predictions then clip components individually to 0–10",
            "pair_weights": PAIR_WEIGHTS,
            "triple_weights": TRIPLE_WEIGHTS,
            "chronology_limitation": spec["chronology_basis"],
            "new_independent_validation": False,
            "current_fatigue_accuracy_validated": False,
            "serving_models_changed": False,
            "player_store_modified": False,
            "sha256": {
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in input_paths
            },
            "versions": {
                name: metadata.version(name)
                for name in (
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "scipy",
                    "threadpoolctl",
                    *(["catboost"] if "catboost" in specs else []),
                )
            },
        },
    )
    print(
        f"Tuning {len(specs)} model families / {sum(map(len, specs.values()))} component settings; {len(candidates(list(specs)))} candidate mixtures",
        flush=True,
    )
    tuned = run_jobs(
        tune_person,
        [(p, columns, specs, cutoff) for p in people],
        args.workers,
        args.output / "tuning-checkpoints",
        "Earlier component tuning",
    )
    plans, global_components, selection = select_plans(
        tuned, data.set_index("sample_id", drop=False), specs
    )
    write_json(args.output / "selection-trials.json", selection)
    write_json(args.output / "selected-recipes.json", plans)
    fixed = fixed_plans(list(specs), global_components)
    full_plans = {person: {**fixed, **own} for person, own in plans.items()}
    write_json(args.output / "all-replay-plans.json", full_plans)
    print(
        "Earlier globally selected blend: "
        + json.dumps(plans[sorted(plans)[0]]["global_best_blend"]["weights"]),
        flush=True,
    )
    replay = run_jobs(
        replay_person,
        [(p, columns, full_plans[str(p.participant_id.iloc[0])]) for p in people],
        args.workers,
        args.output / "replay-checkpoints",
        "Later multi-algorithm replay",
    )
    forecasts = pd.DataFrame(
        [row for result in replay for row in result["forecasts"]]
    ).sort_values(["policy", "sample_id"])
    source, expected = (
        data.set_index("sample_id", drop=False),
        set(data.loc[data.split.eq("test"), "sample_id"]),
    )
    scores = {}
    for policy, frame in forecasts.groupby("policy"):
        if frame.sample_id.duplicated().any() or set(frame.sample_id) != expected:
            raise ValueError("Every blend must forecast the same complete later period")
        scores[policy] = score_frame(
            source.loc[frame.sample_id], frame.prediction_native.to_numpy(), spec
        )
    prior = (
        pd.read_csv(ROOT / "reports/offline-blend-test/predictions.csv")
        .query("method == 'blend_50_50'")
        .set_index("sample_id")
    )
    baseline = forecasts.query("policy == 'current_rf_svr'").set_index("sample_id")
    if set(prior.index) != set(baseline.index):
        raise ValueError("Reference coverage differs")
    parity = float(
        abs(
            baseline.prediction_native - prior.loc[baseline.index].prediction_native
        ).max()
    )
    if parity > 1e-12:
        raise ValueError("Current RF/SVR baseline is not reproduced")
    forecasts.to_csv(args.output / "predictions.csv", index=False)
    write_json(args.output / "scores.json", scores)
    pd.DataFrame(
        [
            {"policy": name, **row}
            for name, score in scores.items()
            for row in score["per_person"]
        ]
    ).to_csv(args.output / "per-player.csv", index=False)
    write_json(
        args.output / "verification.json",
        {
            "people": len(people),
            "later_reports_per_policy": len(expected),
            "families": len(specs),
            "policies": len(scores),
            "earlier_candidate_mixtures": len(candidates(list(specs))),
            "production_baseline_max_prediction_difference": parity,
            "all_policies_same_forecast_ids": True,
        },
    )
    print(
        "SELECTED POLICY ERRORS "
        + json.dumps(
            {
                name: scores[name]["mae_scale_points_0_10"]
                for name in ["current_rf_svr", *plans[sorted(plans)[0]]]
            }
        ),
        flush=True,
    )
    print(
        "LOWEST OBSERVED "
        + json.dumps(
            sorted(
                [
                    (name, score["mae_scale_points_0_10"])
                    for name, score in scores.items()
                ],
                key=lambda item: item[1],
            )[:10]
        ),
        flush=True,
    )
    print(f"Saved results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
