"""Earlier-only parameter/feature search followed by a frozen-policy replay.

Research on cached whole-session exertion, not validated current fatigue.
Never writes player stores or serving artifacts. The outer period is reused.
Feature damping is applied AFTER scaling, to SVR only: positive rescaling is
not a feature-importance control for a decision tree.
"""

import argparse
import hashlib
import importlib.metadata as metadata
import itertools
import json
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from fatigue_dataset import read_package, score_frame
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVR

from tacticaltrack.fatigue_models import RandomForestSVRBlend, SessionScaler

ROOT = Path(__file__).resolve().parents[1]
TRACK = "soccermon_session_rpe"
DEFAULT_RF = (250, 2, 8, 1.0)
DEFAULT_SVR = (0.3, 0.05)
FORESTS = (
    DEFAULT_RF,
    (100, 2, 8, 1.0),
    (500, 2, 8, 1.0),
    (250, 1, 8, 1.0),
    (250, 2, 4, 1.0),
    (250, 2, 16, 1.0),
    (250, 3, 8, 1.0),
    (250, 4, 4, 1.0),
    (250, 4, 8, 1.0),
    (250, 6, 3, 1.0),
    (250, 2, 8, 0.5),
    (250, 2, 8, 0.75),
)
SVRS = tuple(
    itertools.product(
        (0.01, 0.03, 0.1, 0.3, 1.0, 3.0), (0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8)
    )
)
BLEND_WEIGHTS = (0, 0.25, 0.5, 0.75, 1)
GROUPS = {
    "duration_coverage": (
        "duration_s",
        "observed_duration_s",
        "observed_coverage_ratio",
    ),
    "distance": ("distance_from_speed_m",),
    "speed": (
        "mean_speed_mps",
        "max_speed_mps",
        "p95_speed_mps",
        "speed_std_mps",
        "speed_variation_mps",
    ),
    "intensity": (
        "stationary_ratio",
        "walking_ratio",
        "jogging_ratio",
        "running_ratio",
        "sprinting_ratio",
        "session_high_speed_time_s",
    ),
    "acceleration_braking": (
        "mean_positive_acceleration_mps2",
        "mean_deceleration_mps2",
        "peak_acceleration_mps2",
        "peak_deceleration_mps2",
        "high_acceleration_ratio",
        "high_deceleration_ratio",
        "mean_abs_speed_jerk_mps3",
    ),
    "events": ("acceleration_events", "deceleration_events", "starts", "stops"),
}
COMPACT = (
    "duration_s",
    "distance_from_speed_m",
    "mean_speed_mps",
    "p95_speed_mps",
    "speed_std_mps",
    "stationary_ratio",
    "session_high_speed_time_s",
    "observed_coverage_ratio",
)
WORKLOAD = (
    "duration_s",
    "distance_from_speed_m",
    "mean_speed_mps",
    "session_high_speed_time_s",
    "observed_coverage_ratio",
)


def ordered(frame):
    return frame.sort_values(
        ["session_order_start", "report_order", "sample_id"]
    ).reset_index(drop=True)


def weights(frame):
    return 1 / frame.groupby("session_id").sample_id.transform("size").to_numpy(float)


def assert_earlier(training, query):
    if (
        training.empty
        or query.empty
        or not (
            training.session_order_end.max() < query.session_order_start.min()
            and training.report_order.max() < query.session_order_start.min()
            and set(training.session_id).isdisjoint(query.session_id)
        )
    ):
        raise ValueError("Training session or answer reaches forecast cutoff")


def validate_person(frame):
    if (
        frame.empty
        or frame.participant_id.nunique() != 1
        or frame.sample_id.duplicated().any()
    ):
        raise ValueError("Expected unique reports from one person")
    if (
        frame.session_id.isna().any()
        or frame.groupby("session_id").split.nunique().gt(1).any()
    ):
        raise ValueError("Missing session IDs or session crossing outer split")
    for key in ("session_order_start", "session_order_end", "report_order"):
        if frame[key].isna().any():
            raise ValueError("Missing chronology keys")
    if not set(frame.split).issubset({"train", "test"}):
        raise ValueError("Unknown outer split")
    sessions = (
        frame.groupby("session_id")
        .agg(start=("session_order_start", "min"), end=("session_order_end", "max"))
        .sort_values("start")
    )
    if (sessions.end < sessions.start).any() or any(
        sessions.end.iloc[i] >= sessions.start.iloc[i + 1]
        for i in range(len(sessions) - 1)
    ):
        raise ValueError("Invalid or overlapping sessions")
    y = frame.target_native.to_numpy(float)
    if not np.isfinite(y).all() or ((y < 0) | (y > 10)).any():
        raise ValueError("Expected finite genuine 0–10 exertion reports")
    assert_earlier(
        frame.loc[frame.split.eq("train")], frame.loc[frame.split.eq("test")]
    )


def inner_folds(history):
    """Three expanding blocks. Selection never receives an outer-test row."""
    if history.empty or not history.split.eq("train").all():
        raise ValueError("Only the initial training prefix may enter selection")
    ids = history.groupby("session_id").session_order_start.min().sort_values().index
    n = len(ids)
    if n < 12:
        raise ValueError("Need 12 earlier sessions for three folds")
    edges = (n // 2, 2 * n // 3, 5 * n // 6, n)
    folds = []
    for start, end in zip(edges[:-1], edges[1:], strict=True):
        query = ordered(history.loc[history.session_id.isin(ids[start:end])])
        training = history.loc[history.session_id.isin(ids[:start])]
        available = training.groupby("session_id").agg(
            end=("session_order_end", "max"), answer=("report_order", "max")
        )
        cutoff = query.session_order_start.min()
        keep = available.index[(available.end < cutoff) & (available.answer < cutoff)]
        training = ordered(training.loc[training.session_id.isin(keep)])
        assert_earlier(training, query)
        folds.append((training, query))
    return folds


def make_profiles(columns):
    profiles = {"all": {"columns": list(columns), "damp": {}}}
    groups = {name: [f"soc_{key}" for key in values] for name, values in GROUPS.items()}
    units = {
        **{key: [key] for key in columns},
        **{f"group_{key}": value for key, value in groups.items()},
    }
    for name, affected in units.items():
        if not set(affected).issubset(columns):
            raise ValueError("Feature group is not in the declared measured contract")
        profiles[f"drop:{name}"] = {
            "columns": [c for c in columns if c not in affected],
            "damp": {},
        }
        for factor in (0.25, 0.5):
            profiles[f"damp:{name}:{factor}"] = {
                "columns": list(columns),
                "damp": dict.fromkeys(affected, factor),
            }
    for name, keys in (("compact", COMPACT), ("workload", WORKLOAD)):
        profiles[name] = {"columns": [f"soc_{key}" for key in keys], "damp": {}}
    return profiles


def standardized(training, query, profile):
    x, q = training[profile["columns"]], query[profile["columns"]]
    scaler = SessionScaler().fit(x, sample_weight=weights(training))
    z, query_z = scaler.transform(x), scaler.transform(q)
    factors = np.array([profile["damp"].get(c, 1.0) for c in profile["columns"]])
    if not np.isfinite(factors).all() or ((factors <= 0) | (factors > 1)).any():
        raise ValueError("Damping factors must be finite in (0, 1]")
    return z, query_z, z * factors, query_z * factors


def fit_component(kind, config, z, query_z, y, w):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        if kind == "rf":
            trees, depth, leaf, max_features = config
            model = RandomForestRegressor(
                n_estimators=trees,
                max_depth=depth,
                min_samples_leaf=leaf,
                max_features=max_features,
                random_state=42,
                n_jobs=1,
            )
        else:
            c, epsilon = config
            model = LinearSVR(
                C=c,
                epsilon=epsilon,
                loss="squared_epsilon_insensitive",
                dual="auto",
                tol=1e-5,
                max_iter=50000,
                random_state=42,
            )
        model.fit(z, y, sample_weight=w)
        return RandomForestSVRBlend._bounded_component(model, query_z)


def fold_components(folds, profile, rf_configs, svr_configs, cache):
    output = {"rf": {}, "svr": {}}
    for kind, configs in (("rf", rf_configs), ("svr", svr_configs)):
        for config in configs:
            parts = []
            for index, (training, query) in enumerate(folds):
                # Forests intentionally ignore SVR damping. Cache only exact
                # component predictions, never reuse fitted state across folds.
                key = (
                    index,
                    tuple(profile["columns"]),
                    tuple(sorted(profile["damp"].items())) if kind == "svr" else (),
                    kind,
                    tuple(config),
                )
                if key not in cache:
                    z, q, dz, dq = standardized(training, query, profile)
                    cache[key] = fit_component(
                        kind,
                        config,
                        z if kind == "rf" else dz,
                        q if kind == "rf" else dq,
                        training.target_native.to_numpy(float),
                        weights(training),
                    )
                parts.append(cache[key])
            output[kind][tuple(config)] = np.concatenate(parts)
    return output


def recipe(profile="all", rf=DEFAULT_RF, svr=DEFAULT_SVR, rf_weight=0.5):
    return {
        "profile": profile,
        "rf": list(rf),
        "svr": list(svr),
        "rf_weight": rf_weight,
    }


def recipe_key(value):
    return json.dumps(value, sort_keys=True)


def trial_scores(prediction, truth, w):
    error = prediction - truth
    return {
        "mae": float(np.average(abs(error), weights=w)),
        "mse": float(np.average(error**2, weights=w)),
    }


def fold_audit(folds):
    return [
        {
            "training_ids": t.sample_id.tolist(),
            "validation_ids": q.sample_id.tolist(),
            "latest_training_end": str(t.session_order_end.max()),
            "latest_training_answer": str(t.report_order.max()),
            "validation_start": str(q.session_order_start.min()),
        }
        for t, q in folds
    ]


def screen_person(person, profiles, cutoff):
    prefix = person.loc[
        person.split.eq("train")
        & (person.session_order_end < cutoff)
        & (person.report_order < cutoff)
    ]
    folds = inner_folds(prefix)
    validation = pd.concat([q for _, q in folds], ignore_index=True)
    cache, trials = {}, []
    for name, profile in profiles.items():
        components = fold_components(folds, profile, [DEFAULT_RF], [DEFAULT_SVR], cache)
        prediction = (
            0.5 * components["rf"][DEFAULT_RF] + 0.5 * components["svr"][DEFAULT_SVR]
        )
        trials.append(
            {
                **recipe(name),
                **trial_scores(
                    prediction,
                    validation.target_native.to_numpy(float),
                    weights(validation),
                ),
            }
        )
    return {
        "participant": str(person.participant_id.iloc[0]),
        "trials": trials,
        "folds": fold_audit(folds),
    }


def tune_person(
    person, profiles, cutoff, forests=FORESTS, svrs=SVRS, fractions=BLEND_WEIGHTS
):
    prefix = person.loc[
        person.split.eq("train")
        & (person.session_order_end < cutoff)
        & (person.report_order < cutoff)
    ]
    folds = inner_folds(prefix)
    validation = pd.concat([q for _, q in folds], ignore_index=True)
    truth, w = validation.target_native.to_numpy(float), weights(validation)
    cache, trials = {}, []
    for name, profile in profiles.items():
        components = fold_components(folds, profile, forests, svrs, cache)
        for rf, svr, fraction in itertools.product(forests, svrs, fractions):
            prediction = (
                fraction * components["rf"][rf]
                + (1 - fraction) * components["svr"][svr]
            )
            trials.append(
                {
                    **recipe(name, rf, svr, fraction),
                    **trial_scores(prediction, truth, w),
                }
            )
    return {
        "participant": str(person.participant_id.iloc[0]),
        "trials": trials,
        "folds": fold_audit(folds),
    }


def rank_key(trial):
    incumbent = recipe_key({k: trial[k] for k in recipe()}) == recipe_key(recipe())
    return (
        trial["mae"],
        trial["mse"],
        not incumbent,
        recipe_key({k: trial[k] for k in recipe()}),
    )


def choose(trials, predicate=lambda t: True):
    eligible = [t for t in trials if predicate(t)]
    if not eligible:
        raise ValueError("No candidate on the common folds")
    return min(eligible, key=rank_key)


def aggregate_trials(results):
    grouped = {}
    for result in results:
        for trial in result["trials"]:
            key = recipe_key({k: trial[k] for k in recipe()})
            grouped.setdefault(key, []).append(trial)
    if any(len(values) != len(results) for values in grouped.values()):
        raise ValueError("Every candidate must cover every person")
    return [
        {
            **json.loads(key),
            "mae": float(np.mean([t["mae"] for t in values])),
            "mse": float(np.mean([t["mse"] for t in values])),
        }
        for key, values in grouped.items()
    ]


def select_policies(screens, tuned):
    screen_global, tune_global = aggregate_trials(screens), aggregate_trials(tuned)
    fixed = lambda t: t["profile"] == "all" and t["rf_weight"] == 0.5
    choices = {
        "baseline_50_50": recipe(),
        "epsilon_only": choose(
            tune_global,
            lambda t: (
                fixed(t)
                and tuple(t["rf"]) == DEFAULT_RF
                and t["svr"][0] == DEFAULT_SVR[0]
            ),
        ),
        "svr_tuned": choose(
            tune_global, lambda t: fixed(t) and tuple(t["rf"]) == DEFAULT_RF
        ),
        "rf_tuned": choose(
            tune_global, lambda t: fixed(t) and tuple(t["svr"]) == DEFAULT_SVR
        ),
        "settings_tuned": choose(tune_global, fixed),
        "blend_weight_tuned": choose(
            tune_global,
            lambda t: (
                t["profile"] == "all"
                and tuple(t["rf"]) == DEFAULT_RF
                and tuple(t["svr"]) == DEFAULT_SVR
            ),
        ),
        "feature_removal": choose(
            screen_global, lambda t: not t["profile"].startswith("damp:")
        ),
        "feature_damping": choose(
            screen_global,
            lambda t: t["profile"] == "all" or t["profile"].startswith("damp:"),
        ),
        "joint_global": choose(tune_global),
    }
    plans = {}
    for screen in screens:
        person = screen["participant"]
        own_tuned = next(r for r in tuned if r["participant"] == person)
        local = {
            **choices,
            "joint_personal": choose(own_tuned["trials"]),
            "feature_removal_personal": choose(
                screen["trials"], lambda t: not t["profile"].startswith("damp:")
            ),
            "feature_damping_personal": choose(
                screen["trials"],
                lambda t: t["profile"] == "all" or t["profile"].startswith("damp:"),
            ),
        }
        plans[person] = {
            name: {k: value[k] for k in recipe()} for name, value in local.items()
        }
    return plans


def replay_person(person, profiles, plans):
    history = ordered(person.loc[person.split.eq("train")])
    later = ordered(person.loc[person.split.eq("test")])
    rows, audit = [], []
    for _, answer in later.groupby("session_id", sort=False):
        assert_earlier(history, answer)
        cache, components = {}, {}
        folds = [(history, answer)]
        for choice in plans.values():
            key = recipe_key(choice)
            if key not in components:
                pieces = fold_components(
                    folds,
                    profiles[choice["profile"]],
                    [tuple(choice["rf"])],
                    [tuple(choice["svr"])],
                    cache,
                )
                fraction = choice["rf_weight"]
                components[key] = (
                    fraction * pieces["rf"][tuple(choice["rf"])]
                    + (1 - fraction) * pieces["svr"][tuple(choice["svr"])]
                )
        forecasts = {
            name: components[recipe_key(choice)] for name, choice in plans.items()
        }
        forecasts["historical_mean"] = np.full(
            len(answer), np.average(history.target_native, weights=weights(history))
        )
        for policy, prediction in forecasts.items():
            rows.extend(
                {"policy": policy, "sample_id": sid, "prediction_native": float(value)}
                for sid, value in zip(answer.sample_id, prediction, strict=True)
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
        # Reveal the genuine answer only after ALL policies have forecast.
        history = pd.concat([history, answer], ignore_index=True)
    return {
        "participant": str(person.participant_id.iloc[0]),
        "forecasts": rows,
        "audit": audit,
    }


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def run_jobs(function, args, workers, output, label):
    results = []
    output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(function, *item) for item in args]
        for job in as_completed(jobs):
            result = job.result()
            identity = hashlib.sha256(result["participant"].encode()).hexdigest()[:16]
            write_json(output / f"{identity}.json", result)
            results.append(result)
            print(f"{label}: {len(results)}/{len(jobs)} players complete", flush=True)
    return sorted(results, key=lambda r: r["participant"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "data/benchmarks/fatigue-suite-v2"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/blend-sensitivity-2026-12-02"
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory; preserve previous experiments")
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
    profiles = make_profiles(spec["feature_profiles"]["motion"])
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output / "provenance.json",
        {
            "target": spec["native_scale_name"],
            "common_selection_cutoff": cutoff,
            "screen_profiles": profiles,
            "forests": FORESTS,
            "svrs": SVRS,
            "rf_weights": BLEND_WEIGHTS,
            "selection": "three earlier expanding whole-session folds, all players strictly before common first outer test; screen features with production settings then jointly tune six shortlisted profiles",
            "damping": "SVR only, after training-only weighted scaling; forest uses undamped standardized inputs",
            "replay": "freeze selected settings; predict whole session, reveal true answer, refit for next session",
            "people": len(people),
            "later_reports": int(data.split.eq("test").sum()),
            "chronology_limitation": spec["chronology_basis"],
            "new_independent_validation": False,
            "current_fatigue_accuracy_validated": False,
            "serving_models_changed": False,
            "player_store_modified": False,
            "sha256": {
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [
                    Path(__file__),
                    args.dataset / "observations.csv",
                    args.dataset / "schema.json",
                    ROOT / "src/tacticaltrack/fatigue_models.py",
                    ROOT / "scripts/fatigue_dataset.py",
                ]
            },
            "versions": {
                name: metadata.version(name)
                for name in ("numpy", "pandas", "scikit-learn", "scipy")
            },
        },
    )
    print(
        f"Screening {len(profiles)} profiles on earlier data; common cutoff {cutoff}",
        flush=True,
    )
    screens = run_jobs(
        screen_person,
        [(p, profiles, cutoff) for p in people],
        args.workers,
        args.output / "screen-checkpoints",
        "Feature screening",
    )
    screen_global = aggregate_trials(screens)
    screen_base = next(t for t in screen_global if t["profile"] == "all")["mae"]
    pd.DataFrame(
        [
            {**t, "mae_delta_vs_all": t["mae"] - screen_base}
            for t in sorted(screen_global, key=rank_key)
        ]
    ).to_csv(args.output / "feature-screen.csv", index=False)
    drops = sorted(
        [t for t in screen_global if t["profile"].startswith("drop:")], key=rank_key
    )[:2]
    damping = choose(screen_global, lambda t: t["profile"].startswith("damp:"))
    shortlist = list(
        dict.fromkeys(
            [
                "all",
                "compact",
                "workload",
                *[t["profile"] for t in drops],
                damping["profile"],
            ]
        )
    )
    write_json(args.output / "shortlist.json", shortlist)
    print("Earlier-only shortlist: " + json.dumps(shortlist), flush=True)
    tuned = run_jobs(
        tune_person,
        [(p, {name: profiles[name] for name in shortlist}, cutoff) for p in people],
        args.workers,
        args.output / "tuning-checkpoints",
        "Parameter search",
    )
    global_trials = aggregate_trials(tuned)
    pd.DataFrame(sorted(global_trials, key=rank_key)).to_csv(
        args.output / "parameter-grid.csv", index=False
    )
    plans = select_policies(screens, tuned)
    write_json(args.output / "selected-recipes.json", plans)
    replays = run_jobs(
        replay_person,
        [(p, profiles, plans[str(p.participant_id.iloc[0])]) for p in people],
        args.workers,
        args.output / "replay-checkpoints",
        "Later-session replay",
    )
    predictions = pd.DataFrame(
        [r for result in replays for r in result["forecasts"]]
    ).sort_values(["policy", "sample_id"])
    source, expected = (
        data.set_index("sample_id", drop=False),
        set(data.loc[data.split.eq("test"), "sample_id"]),
    )
    scores = {}
    for policy, frame in predictions.groupby("policy"):
        if frame.sample_id.duplicated().any() or set(frame.sample_id) != expected:
            raise ValueError(
                "Every policy must forecast the same complete later period"
            )
        scores[policy] = score_frame(
            source.loc[frame.sample_id], frame.prediction_native.to_numpy(), spec
        )
    reference = ROOT / "reports/offline-blend-test/predictions.csv"
    parity = None
    if (
        args.dataset.resolve() == (ROOT / "data/benchmarks/fatigue-suite-v2").resolve()
        and reference.exists()
    ):
        old = (
            pd.read_csv(reference)
            .query("method == 'blend_50_50'")
            .set_index("sample_id")
        )
        current = predictions.query("policy == 'baseline_50_50'").set_index("sample_id")
        if set(old.index) != set(current.index):
            raise ValueError("Reference has different report coverage")
        parity = float(
            abs(
                current.prediction_native - old.loc[current.index].prediction_native
            ).max()
        )
        if parity > 1e-12:
            raise ValueError("Baseline differs from the saved production recipe")
    predictions.to_csv(args.output / "predictions.csv", index=False)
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
            "players": len(people),
            "later_reports_per_policy": len(expected),
            "policies": len(scores),
            "screen_profiles": len(profiles),
            "joint_shortlist_profiles": len(shortlist),
            "parameter_recipes_per_person": len(tuned[0]["trials"]),
            "production_baseline_max_difference": parity,
            "all_policies_same_forecast_ids": True,
            "new_independent_validation": False,
        },
    )
    print(
        "LATER ERRORS "
        + json.dumps({name: s["mae_scale_points_0_10"] for name, s in scores.items()}),
        flush=True,
    )
    print(f"Results saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
