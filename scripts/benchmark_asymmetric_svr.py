"""Experimental internal asymmetric squared-epsilon SVR, without score offsets.

Use the ordinary LinearSVR objective at ratio one. Larger ratios make each
underprediction error more expensive inside fitting, changing learned slopes
and intercept. Genuine targets and per-session observation weights stay intact.
This research runner never changes serving modules, stores or artifacts.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_blend_sensitivity import assert_earlier, inner_folds, ordered, weights
from benchmark_multi_algorithm_blends import component_forecasts
from benchmark_opposite_bias_blends import direction, mean_stats
from fatigue_dataset import read_package, score_frame
from report_blend_sensitivity import independent_metrics
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from tacticaltrack.fatigue_models import RandomForestSVRBlend, SessionScaler

ROOT = Path(__file__).resolve().parents[1]
RATIOS = (1.0, 2.0, 4.0, 9.0, 16.0)
FRACTIONS = (0.1, 0.25, 0.5, 0.75, 0.9)


def objective(theta, design, y, sample_weight, c, epsilon, ratio):
    """L2 coefficients INCLUDING intercept, as in default LinearSVR bias=1.

    Normalize the side costs to sum to two, retaining the same C scale:
    loss_under/loss_over = ratio; ratio=1 gives the ordinary squared loss.
    """
    residual = y - design @ theta
    under = np.maximum(residual - epsilon, 0)
    over = np.maximum(-residual - epsilon, 0)
    under_cost, over_cost = 2 * ratio / (1 + ratio), 2 / (1 + ratio)
    loss = 0.5 * np.dot(theta, theta) + c * np.dot(
        sample_weight, under_cost * under**2 + over_cost * over**2
    )
    gradient = theta + 2 * c * design.T @ (
        sample_weight * (over_cost * over - under_cost * under)
    )
    return float(loss), gradient


class AsymmetricLinearSVR(RegressorMixin, BaseEstimator):
    """Custom convex research solver; not a hidden option of sklearn LinearSVR."""

    def __init__(self, C=0.3, epsilon=0.05, under_ratio=1.0, max_iter=20000):
        self.C, self.epsilon, self.under_ratio, self.max_iter = (
            C,
            epsilon,
            under_ratio,
            max_iter,
        )

    def fit(self, x, y, sample_weight=None):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if (
            x.ndim != 2
            or 0 in x.shape
            or not np.isfinite(x).all()
            or y.shape != (len(x),)
            or not np.isfinite(y).all()
            or ((y < 0) | (y > 10)).any()
        ):
            raise ValueError(
                "Expected finite aligned features and genuine 0–10 targets"
            )
        w = (
            np.ones(len(x))
            if sample_weight is None
            else np.asarray(sample_weight, float)
        )
        if w.shape != (len(x),) or not np.isfinite(w).all() or (w <= 0).any():
            raise ValueError("Expected aligned positive session weights")
        if not (
            np.isfinite(self.C)
            and self.C > 0
            and np.isfinite(self.epsilon)
            and self.epsilon >= 0
            and np.isfinite(self.under_ratio)
            and self.under_ratio >= 1
            and self.max_iter > 0
        ):
            raise ValueError("Invalid asymmetric SVR configuration")
        design = np.column_stack([x, np.ones(len(x))])
        with threadpool_limits(limits=1):
            solved = minimize(
                objective,
                np.zeros(design.shape[1]),
                args=(design, y, w, self.C, self.epsilon, self.under_ratio),
                method="L-BFGS-B",
                jac=True,
                options={
                    "maxiter": self.max_iter,
                    "ftol": 1e-13,
                    "gtol": 1e-9,
                    "maxls": 50,
                },
            )
        if (
            not solved.success
            or not np.isfinite(solved.x).all()
            or not np.isfinite(solved.fun)
        ):
            raise ValueError(f"Asymmetric SVR optimizer failed: {solved.message}")
        self.coef_, self.intercept_ = solved.x[:-1].copy(), float(solved.x[-1])
        self.n_features_in_ = x.shape[1]
        self.fit_diagnostics_ = {
            "objective": float(solved.fun),
            "iterations": int(solved.nit),
            "gradient_max_abs": float(np.max(abs(solved.jac))),
            "solver_success": True,
        }
        return self

    def predict(self, x):
        check_is_fitted(self, ["coef_", "intercept_"])
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != self.n_features_in_ or not np.isfinite(x).all():
            raise ValueError("Prediction requires matching finite feature columns")
        prediction = x @ self.coef_ + self.intercept_
        if not np.isfinite(prediction).all():
            raise ValueError("Nonfinite asymmetric SVR prediction")
        return prediction


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def asym_forecasts(training, query, columns, ratios=RATIOS):
    assert_earlier(training, query)
    w = weights(training)
    scaler = SessionScaler().fit(training[columns], sample_weight=w)
    z, q = scaler.transform(training[columns]), scaler.transform(query[columns])
    forecasts, diagnostics = {}, {}
    for ratio in ratios:
        model = AsymmetricLinearSVR(under_ratio=ratio).fit(
            z, training.target_native.to_numpy(float), sample_weight=w
        )
        forecasts[str(ratio)] = RandomForestSVRBlend._bounded_component(model, q)
        diagnostics[str(ratio)] = model.fit_diagnostics_
    return forecasts, diagnostics


def tune(person, columns, cutoff, old):
    prefix = person.loc[
        person.split.eq("train")
        & (person.session_order_end < cutoff)
        & (person.report_order < cutoff)
    ]
    folds = inner_folds(prefix)
    ids = [sid for _, q in folds for sid in q.sample_id]
    if ids != old["validation_ids"]:
        raise ValueError("Internal and ordinary models must share earlier folds")
    values = [asym_forecasts(t, q, columns) for t, q in folds]
    return {
        "participant": old["participant"],
        "validation_ids": ids,
        "folds": old["folds"],
        "ordinary_trials": old["trials"],
        "asymmetric_predictions": {
            str(r): np.concatenate([p[0][str(r)] for p in values]).tolist()
            for r in RATIOS
        },
        "optimizer_diagnostics": [d for _, d in values],
    }


def context(tunings, source):
    truth, w, ordinary, modified = [], [], {}, {}
    for t in tunings:
        q = source.loc[t["validation_ids"]]
        if (
            not q.split.eq("train").all()
            or not q.participant_id.eq(t["participant"]).all()
        ):
            raise ValueError("Selection uses only own earlier validation")
        truth.extend(q.target_native.to_numpy(float))
        weight = weights(q)
        w.extend(weight / weight.sum() / len(tunings))
        for row in t["ordinary_trials"]:
            key = json.dumps([row["family"], row["parameters"]], sort_keys=True)
            ordinary.setdefault(key, []).extend(row["prediction"])
        for ratio, p in t["asymmetric_predictions"].items():
            modified.setdefault(ratio, []).extend(p)
    return {
        "truth": np.asarray(truth),
        "weights": np.asarray(w),
        "ordinary": {k: np.asarray(v) for k, v in ordinary.items()},
        "modified": {k: np.asarray(v) for k, v in modified.items()},
    }


def select(ctx):
    y, w = ctx["truth"], ctx["weights"]
    ordinary, modified = ctx["ordinary"], ctx["modified"]
    under = {
        k: p for k, p in ordinary.items() if direction(mean_stats(p - y, w)) == "under"
    }
    forest = next(p for k, p in ordinary.items() if json.loads(k)[0] == "random_forest")
    trials, replacements, upper_stats = [], [], {}
    for ratio, p in modified.items():
        stats = mean_stats(p - y, w)
        upper_stats[ratio] = stats
        if float(ratio) <= 1 or direction(stats) != "over":
            continue
        replacements.append({"ratio": ratio, **mean_stats((forest + p) / 2 - y, w)})
        for key, low in under.items():
            for fraction in FRACTIONS:
                trials.append(
                    {
                        "ratio": ratio,
                        "lower": key,
                        "upper_weight": fraction,
                        **mean_stats(fraction * p + (1 - fraction) * low - y, w),
                    }
                )
    rank = lambda t: (t["mae"], t["mse"], json.dumps(t, sort_keys=True))
    same_svr = [t for t in trials if json.loads(t["lower"])[0] == "linear_svr"]
    return {
        "choices": {
            "pair": min(trials, key=rank) if trials else None,
            "same_svr_pair": min(same_svr, key=rank) if same_svr else None,
            "rf_replacement": min(replacements, key=rank) if replacements else None,
        },
        "upper_stats": upper_stats,
        "pair_trials": trials,
        "replacement_trials": replacements,
        "under_candidates": len(under),
    }


def replay(person, columns, plans, caches, refs):
    history, later = (
        ordered(person.loc[person.split.eq("train")]),
        ordered(person.loc[person.split.eq("test")]),
    )
    cache = {}
    for c in caches:
        for r in c["component_forecasts"]:
            key = r["sample_id"], r["component_key"]
            if key in cache and not np.isclose(
                cache[key], r["prediction"], atol=1e-12, rtol=0
            ):
                raise ValueError("Ordinary caches disagree")
            cache[key] = r["prediction"]
    refs = refs.set_index(["policy", "sample_id"]).prediction_native
    needed = {p["lower"] for p in plans.values() if p is not None and "lower" in p}
    forest_key = json.dumps(
        ["random_forest", {"n_estimators": 250, "max_depth": 2, "min_samples_leaf": 8}],
        sort_keys=True,
    )
    needed.add(forest_key)
    rows, parts, audit, diagnostics = [], [], [], []
    for position, (_, answer) in enumerate(later.groupby("session_id", sort=False)):
        assert_earlier(history, answer)
        for c in caches:
            if (
                c["audit"][position]["training_ids"] != history.sample_id.tolist()
                or c["audit"][position]["forecast_ids"] != answer.sample_id.tolist()
            ):
                raise ValueError("Old and new forecasts need identical histories")
        missing = [
            key
            for key in needed
            if any((sid, key) not in cache for sid in answer.sample_id)
        ]
        if missing:
            output = component_forecasts(
                history, answer, columns, [tuple(json.loads(k)) for k in missing]
            )
            for key, values in output.items():
                cache.update(
                    {
                        (sid, key): float(p)
                        for sid, p in zip(answer.sample_id, values, strict=True)
                    }
                )
        asymmetric, info = asym_forecasts(history, answer, columns)
        diagnostics.append({"forecast_ids": answer.sample_id.tolist(), "fits": info})
        for i, sid in enumerate(answer.sample_id):
            current = float(refs.loc["current_rf_svr", sid])
            forest = cache[sid, forest_key]
            for key in sorted(needed):
                parts.append(
                    {"sample_id": sid, "key": key, "prediction": cache[sid, key]}
                )
            for ratio in RATIOS:
                parts.append(
                    {
                        "sample_id": sid,
                        "key": f"internal_ratio:{ratio}",
                        "prediction": float(asymmetric[str(ratio)][i]),
                    }
                )
                value = (forest + asymmetric[str(ratio)][i]) / 2
                rows.append(
                    {
                        "policy": f"fixed_rf_internal_ratio_{ratio}",
                        "sample_id": sid,
                        "prediction_native": float(value),
                        "fallback": False,
                    }
                )
            for name, choice in plans.items():
                if choice is None:
                    value = current
                elif name.endswith("rf_replacement"):
                    value = (forest + asymmetric[choice["ratio"]][i]) / 2
                else:
                    value = (
                        choice["upper_weight"] * asymmetric[choice["ratio"]][i]
                        + (1 - choice["upper_weight"]) * cache[sid, choice["lower"]]
                    )
                rows.append(
                    {
                        "policy": name,
                        "sample_id": sid,
                        "prediction_native": float(value),
                        "fallback": choice is None,
                    }
                )
            for name in (
                "current_rf_svr",
                "prior_natural_opposite",
                "prior_quantile_pair",
            ):
                rows.append(
                    {
                        "policy": name,
                        "sample_id": sid,
                        "prediction_native": float(refs.loc[name, sid]),
                        "fallback": False,
                    }
                )
        audit.append(
            {
                "training_ids": history.sample_id.tolist(),
                "forecast_ids": answer.sample_id.tolist(),
            }
        )
        history = pd.concat([history, answer], ignore_index=True)
    return {
        "participant": str(person.participant_id.iloc[0]),
        "forecasts": rows,
        "component_forecasts": parts,
        "audit": audit,
        "optimizer_diagnostics": diagnostics,
    }


def jobs(function, args, workers, folder, label):
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(function, *a) for a in args]
        for future in as_completed(futures):
            r = future.result()
            dump(
                folder
                / (
                    hashlib.sha256(r["participant"].encode()).hexdigest()[:16] + ".json"
                ),
                r,
            )
            results.append(r)
            print(f"{label}: {len(results)}/{len(futures)} players", flush=True)
    return sorted(results, key=lambda r: r["participant"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/internal-asymmetric-svr-2026-12-02",
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1 or (args.output.exists() and any(args.output.iterdir())):
        parser.error("Use positive workers and an empty output directory")
    folders = [
        ROOT / "reports" / name
        for name in (
            "multi-algorithm-blends-2026-12-02",
            "opposite-bias-blends-2026-12-02",
            "forced-upper-blends-2026-12-02",
        )
    ]
    for folder in folders:
        for name, expected in json.loads(
            (folder / "sha256sums.json").read_text()
        ).items():
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
                raise ValueError("Prior result package changed")
        for name, expected in json.loads((folder / "provenance.json").read_text())[
            "sha256"
        ].items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Prior evaluated source/data changed: {name}")
    data_root = ROOT / "data/benchmarks/fatigue-suite-v2"
    data, schema = read_package(data_root)
    spec = schema["tracks"]["soccermon_session_rpe"]
    data = data.loc[
        data.track_id.eq("soccermon_session_rpe") & data.benchmark_eligible
    ].copy()
    for column in ("session_order_start", "session_order_end", "report_order"):
        data[column] = pd.to_datetime(data[column], utc=True)
    source = data.set_index("sample_id", drop=False)
    people = {name: p for name, p in data.groupby("participant_id", sort=True)}
    cutoff, columns = (
        data.loc[data.split.eq("test"), "session_order_start"].min(),
        spec["feature_profiles"]["motion"],
    )
    original = {
        t["participant"]: t
        for t in (
            json.loads(p.read_text())
            for p in (folders[0] / "tuning-checkpoints").glob("*.json")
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
        *[f / "sha256sums.json" for f in folders],
    ]
    dump(
        args.output / "provenance.json",
        {
            "target": spec["native_scale_name"],
            "common_cutoff": cutoff,
            "ratios": RATIOS,
            "C": 0.3,
            "epsilon": 0.05,
            "blend_weights": FRACTIONS,
            "objective": "0.5*(||coef||^2+intercept^2)+C*sum(session_weight*(2*r/(1+r)*under_excess^2+2/(1+r)*over_excess^2))",
            "no_post_prediction_offset": True,
            "labels_modified": False,
            "current_fatigue_validated": False,
            "new_independent_validation": False,
            "serving_models_changed": False,
            "sha256": {
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in paths
            },
        },
    )
    tuned = jobs(
        tune,
        [(p, columns, cutoff, original[name]) for name, p in people.items()],
        args.workers,
        args.output / "tuning-checkpoints",
        "Internal-loss fitting",
    )
    shared = select(context(tuned, source))
    personal = {t["participant"]: select(context([t], source)) for t in tuned}
    dump(args.output / "selection.json", {"global": shared, "personal": personal})
    plans = {
        name: {
            **{f"global_{k}": v for k, v in shared["choices"].items()},
            **{f"personal_{k}": v for k, v in own["choices"].items()},
        }
        for name, own in personal.items()
    }
    dump(args.output / "selected-recipes.json", plans)
    caches = [
        {
            r["participant"]: r
            for r in (
                json.loads(p.read_text())
                for p in (f / "replay-checkpoints").glob("*.json")
            )
        }
        for f in folders
    ]
    refs = pd.read_csv(folders[2] / "predictions.csv")
    refs = refs.loc[
        refs.policy.isin(
            ["current_rf_svr", "prior_opposite_personal", "global_quantile"]
        )
    ].copy()
    refs["policy"] = refs.policy.replace(
        {
            "prior_opposite_personal": "prior_natural_opposite",
            "global_quantile": "prior_quantile_pair",
        }
    )
    result = jobs(
        replay,
        [
            (p, columns, plans[name], [c[name] for c in caches], refs)
            for name, p in people.items()
        ],
        args.workers,
        args.output / "replay-checkpoints",
        "Internal-loss replay",
    )
    forecasts = pd.DataFrame([r for p in result for r in p["forecasts"]]).sort_values(
        ["policy", "sample_id"]
    )
    expected = set(data.loc[data.split.eq("test"), "sample_id"])
    scores = {}
    for policy, part in forecasts.groupby("policy"):
        if part.sample_id.duplicated().any() or set(part.sample_id) != expected:
            raise ValueError("Policies need identical forecast coverage")
        scores[policy] = score_frame(
            source.loc[part.sample_id], part.prediction_native.to_numpy(), spec
        )
        for metric, value in independent_metrics(
            source.loc[part.sample_id], part.prediction_native.to_numpy()
        ).items():
            if value is not None and not np.isclose(
                value, scores[policy][metric], atol=1e-12, rtol=0
            ):
                raise ValueError("Independent metric mismatch")
    forecasts.to_csv(args.output / "predictions.csv", index=False)
    dump(args.output / "scores.json", scores)
    pd.DataFrame(
        [{"policy": name, **p} for name, s in scores.items() for p in s["per_person"]]
    ).to_csv(args.output / "per-player.csv", index=False)
    print(
        "LATER RESULTS "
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
