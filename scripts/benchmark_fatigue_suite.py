"""Reproducible same-person, future-session research comparison; no serving writes.

Run one --track per process. Checkpoints are tied to code, data and dependencies.
All selection uses inner validation only; outer labels are used only for scoring.
"""

import argparse
import hashlib
import importlib.metadata as metadata
import inspect
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_model_families import regression_specs
from fatigue_dataset import read_package, scale_position, score_frame
from sklearn.base import clone
from sklearn.ensemble import (
    BaggingRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (
    PoissonRegressor,
    QuantileRegressor,
    RANSACRegressor,
    SGDRegressor,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor, ExtraTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/benchmarks/fatigue-suite-v2"
DEFAULT_OUT = ROOT / "reports/fatigue-suite-v2-model-comparison"


def registry():
    models = regression_specs()
    models.update(
        {
            "quantile_regression": [
                QuantileRegressor(quantile=0.5, alpha=a, solver="highs")
                for a in (0, 0.1)
            ],
            "sgd_squared": [
                SGDRegressor(alpha=a, max_iter=3000, tol=1e-5, random_state=42)
                for a in (0.001, 0.1)
            ],
            "sgd_huber": [
                SGDRegressor(
                    loss="huber",
                    epsilon=0.2,
                    alpha=0.01,
                    max_iter=3000,
                    tol=1e-5,
                    random_state=42,
                )
            ],
            "poisson_log_link": [
                PoissonRegressor(alpha=a, max_iter=500) for a in (1, 10)
            ],
            "ransac": [
                RANSACRegressor(
                    estimator=None, min_samples=2, max_trials=100, random_state=42
                )
            ],
            "extra_tree": [
                ExtraTreeRegressor(max_depth=d, min_samples_leaf=2, random_state=42)
                for d in (3, None)
            ],
            "bagging_trees": [
                BaggingRegressor(
                    DecisionTreeRegressor(max_depth=3, min_samples_leaf=2),
                    n_estimators=100,
                    random_state=42,
                    n_jobs=1,
                )
            ],
            "gradient_boosting_huber": [
                GradientBoostingRegressor(
                    loss="huber",
                    n_estimators=150,
                    max_depth=2,
                    min_samples_leaf=3,
                    learning_rate=0.04,
                    random_state=42,
                )
            ],
            "hist_boosting_absolute": [
                HistGradientBoostingRegressor(
                    loss="absolute_error",
                    max_iter=150,
                    max_leaf_nodes=7,
                    min_samples_leaf=5,
                    early_stopping=False,
                    random_state=42,
                )
            ],
            "kernel_ridge_polynomial": [
                KernelRidge(alpha=4, kernel="polynomial", degree=2, gamma=0.1, coef0=1)
            ],
            "gaussian_process_rbf": [
                GaussianProcessRegressor(
                    kernel=RBF(), alpha=0.5, optimizer=None, random_state=42
                )
            ],
            "gam": [{"kind": "gam", "lam": a} for a in (1, 10)],
            "explainable_boosting": [
                {"kind": "ebm", "interactions": a} for a in (0, 2)
            ],
            "hoeffding_tree": [{"kind": "river", "grace_period": a} for a in (10, 50)],
            "last_answer": [{"kind": "history", "method": "last"}],
            "recent_session_mean": [{"kind": "history", "method": "recent"}],
            "exponential_session_mean": [{"kind": "history", "method": "ewma"}],
        }
    )
    return models


def weighted_median(values, weights):
    order = np.argsort(values)
    return float(
        values[order][np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)]
    )


def prepare(train, query, columns):
    """Imputation and centering/scaling use earlier training rows only."""
    w = train.session_weight.to_numpy(float)
    x = train[columns].to_numpy(float)
    q = query[columns].to_numpy(float)
    kept = np.isfinite(x).any(axis=0)
    if not kept.any():
        raise ValueError("No measured feature in earlier training rows")
    x, q = x[:, kept], q[:, kept]
    medians = np.array(
        [
            weighted_median(x[np.isfinite(x[:, j]), j], w[np.isfinite(x[:, j])])
            for j in range(x.shape[1])
        ]
    )
    x = np.where(np.isfinite(x), x, medians)
    q = np.where(np.isfinite(q), q, medians)
    mean = np.average(x, axis=0, weights=w)
    std = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
    std[std < 1e-12] = 1
    audit = dict(
        features=np.array(columns)[kept].tolist(),
        medians=medians.tolist(),
        means=mean.tolist(),
        std=std.tolist(),
        train_ids=train.sample_id.tolist(),
    )
    return (x - mean) / std, (q - mean) / std, audit


def native(position, spec):
    value = np.asarray(position, float)
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite prediction before clipping")
    value = np.clip(value, 0, 10)
    if not spec["higher_native_means_more_fatigue"]:
        value = 10 - value
    return spec["native_min"] + value * (spec["native_max"] - spec["native_min"]) / 10


def predict(template, train, query, columns, spec):
    y = scale_position(train.target_native, spec)
    w = train.session_weight.to_numpy(float)
    info = {"fallback": None, "warnings": []}
    if isinstance(template, dict) and template["kind"] == "history":
        means = (
            pd.DataFrame({"session": train.session_id.values, "y": y})
            .groupby("session", sort=False)
            .y.mean()
            .to_numpy()
        )
        method = template["method"]
        value = (
            y[-1]
            if method == "last"
            else (
                means[-3:].mean()
                if method == "recent"
                else pd.Series(means).ewm(alpha=0.5, adjust=False).mean().iloc[-1]
            )
        )
        return native(np.full(len(query), value), spec), info
    # Universal declared policy; a constant label history cannot identify a sensor mapping.
    if len(y) < 2 or np.ptp(y) < 1e-12:
        info["fallback"] = "one_or_constant_training_label"
        return native(np.full(len(query), np.average(y, weights=w)), spec), info
    x, q, info["preprocessing"] = prepare(train, query, columns)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        if isinstance(template, dict):
            if template["kind"] == "gam":
                from pygam import LinearGAM, s

                terms = s(0, n_splines=5)
                for j in range(1, x.shape[1]):
                    terms += s(j, n_splines=5)
                model = LinearGAM(terms, lam=template["lam"], max_iter=200).fit(
                    x, y, weights=w
                )
                prediction = model.predict(q)
            elif template["kind"] == "ebm":
                from interpret.glassbox import ExplainableBoostingRegressor

                model = ExplainableBoostingRegressor(
                    interactions=template["interactions"],
                    max_rounds=500,
                    outer_bags=4,
                    validation_size=0,
                    early_stopping_rounds=0,
                    smoothing_rounds=20,
                    min_samples_leaf=2,
                    n_jobs=1,
                    random_state=42,
                )
                model.fit(x, y, sample_weight=w)
                prediction = model.predict(q)
            elif template["kind"] == "river":
                from river.tree import HoeffdingTreeRegressor

                model = HoeffdingTreeRegressor(
                    grace_period=template["grace_period"], leaf_prediction="mean"
                )
                for a, b, c in zip(x, y, w):
                    model.learn_one(dict(enumerate(a)), float(b), w=float(c))
                prediction = [model.predict_one(dict(enumerate(a))) for a in q]
            else:
                raise ValueError("Unknown adapter")
        else:
            model = clone(template)
            offset = 0
            if isinstance(model, Pipeline):
                model.fit(x, y, ridge__sample_weight=w)
            elif isinstance(model, GaussianProcessRegressor):
                offset = np.average(y, weights=w)
                model.set_params(alpha=float(model.alpha) / w)
                model.fit(x, y - offset)
            elif type(model).__name__ in ("BayesianRidge", "ARDRegression"):
                offset = np.average(y, weights=w)
                if "sample_weight" in inspect.signature(model.fit).parameters:
                    model.fit(x, y - offset, sample_weight=w)
                else:
                    model.fit(x * np.sqrt(w[:, None]), (y - offset) * np.sqrt(w))
            elif "sample_weight" in inspect.signature(model.fit).parameters:
                model.fit(x, y, sample_weight=w)
            else:
                # BayesianRidge and ARD accept exact weighted least-squares likelihood this way.
                if type(model).__name__ not in ("BayesianRidge", "ARDRegression"):
                    raise TypeError(
                        "Estimator does not support equal-session training weights"
                    )
                offset = np.average(y, weights=w)
                model.fit(x * np.sqrt(w[:, None]), (y - offset) * np.sqrt(w))
            prediction = model.predict(q) + offset
        info["warnings"] = sorted(
            set(
                type(z.message).__name__ + ": " + str(z.message)[:400] for z in recorded
            )
        )
    return native(prediction, spec), info


def evaluate_person(person, spec, columns, models):
    train = person.loc[person.split.eq("train")].sort_values(
        [c for c in ("session_order_start", "report_order", "sample_id") if c in person]
        if "session_order_start" in person
        else ["session_start_utc", "report_time_utc", "sample_id"]
    )
    test = person.loc[person.split.eq("test")].sort_values(
        [c for c in ("session_order_start", "report_order", "sample_id") if c in person]
        if "session_order_start" in person
        else ["session_start_utc", "report_time_utc", "sample_id"]
    )
    earlier = train.loc[train.inner_split.eq("train")]
    validation = train.loc[train.inner_split.eq("validation")]
    start_col = (
        "session_order_start"
        if "session_order_start" in person
        else "session_start_utc"
    )
    end_col = (
        "session_order_end" if "session_order_end" in person else "session_end_utc"
    )
    assert earlier[end_col].max() < validation[start_col].min()
    assert train[end_col].max() < test[start_col].min()
    results = {}
    for family, configs in models.items():
        attempts = []
        for index, template in enumerate(configs):
            start = time.monotonic()
            try:
                p, info = predict(template, earlier, validation, columns, spec)
                metric = score_frame(validation, p, spec)
                attempt = dict(
                    config=index,
                    mae=metric["mae_scale_points_0_10"],
                    rmse=metric["rmse_scale_points_0_10"],
                    prediction_native=p.tolist(),
                    **info,
                )
            except Exception as exc:
                attempt = dict(
                    config=index, error=type(exc).__name__ + ": " + str(exc)[:1000]
                )
            attempt["seconds"] = time.monotonic() - start
            attempts.append(attempt)
        viable = [a for a in attempts if "error" not in a]
        item = dict(
            attempts=attempts,
            validation_ids=validation.sample_id.tolist(),
            test_ids=test.sample_id.tolist(),
        )
        if viable:
            chosen = min(viable, key=lambda a: (a["mae"], a["rmse"], a["config"]))
            item["chosen_config"] = chosen["config"]
            item["inner_mae"] = chosen["mae"]
            try:
                p, info = predict(configs[chosen["config"]], train, test, columns, spec)
                item.update(prediction_native=p.tolist(), outer_fit=info)
            except Exception as exc:
                item["outer_error"] = type(exc).__name__ + ": " + str(exc)[:1000]
        results[family] = item
    return results


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    data, schema = read_package(args.dataset)
    models = registry()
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
        Path(__file__).with_name("fatigue_dataset.py"),
        Path(__file__).with_name("benchmark_model_families.py"),
        Path(args.dataset) / "observations.csv",
        Path(args.dataset) / "schema.json",
    ]
    digest = hashlib.sha256(
        b"".join(p.read_bytes() for p in files)
        + json.dumps(versions, sort_keys=True).encode()
    ).hexdigest()
    provenance = dict(
        fingerprint=digest,
        versions=versions,
        families={name: [str(c) for c in configs] for name, configs in models.items()},
        tracks=list(schema["tracks"]),
    )
    (out / f"provenance-{args.track}.json").write_text(json.dumps(provenance, indent=2))
    local = data.loc[data.track_id.eq(args.track) & data.benchmark_eligible].copy()
    for profile, columns in schema["tracks"][args.track]["feature_profiles"].items():
        for participant, person in local.groupby("participant_id"):
            destination = (
                out
                / "checkpoints"
                / args.track
                / profile
                / f"{participant.replace('/', '_')}.json"
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            if (
                destination.exists()
                and json.loads(destination.read_text()).get("fingerprint") == digest
            ):
                print(f"RESUMED {args.track} {profile} {participant}", flush=True)
                continue
            start = time.monotonic()
            result = evaluate_person(
                person, schema["tracks"][args.track], columns, models
            )
            payload = dict(
                fingerprint=digest,
                track=args.track,
                profile=profile,
                participant=participant,
                results=result,
                seconds=time.monotonic() - start,
            )
            temporary = destination.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload, indent=2, allow_nan=False))
            temporary.replace(destination)
            complete = sum("prediction_native" in v for v in result.values())
            print(
                f"DONE {args.track} {profile} {participant}: {complete}/{len(models)} families {payload['seconds']:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATA))
    parser.add_argument("--output", default=str(DEFAULT_OUT))
    parser.add_argument("--track", required=True)
    run(parser.parse_args())
