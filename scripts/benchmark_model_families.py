"""Broad, exploratory real-data comparisons; never write serving models or stores.

Each family is tuned on inner training folds only. Football holds out later
whole sessions per player; Bath and UCD hold out entire participants. Reused
historical observations do not become fresh prospective validation evidence.
"""

import argparse
import hashlib
import importlib.metadata
import json
import sqlite3
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_longitudinal_soccermon import INPUTS as FOOTBALL_INPUTS
from benchmark_real_running import INPUTS as BATH_INPUTS
from benchmark_real_running import stride_features
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RationalQuadratic
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (
    ARDRegression,
    BayesianRidge,
    ElasticNet,
    HuberRegressor,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, TimeSeriesSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler
from sklearn.svm import SVC, SVR, LinearSVC, LinearSVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


class WeightedNeighbours(RegressorMixin, BaseEstimator):
    """Distance-weighted neighbours also respecting training-session weights."""

    def __init__(self, n_neighbors=7):
        self.n_neighbors = n_neighbors

    def fit(self, x, y, sample_weight=None):
        self.search_ = NearestNeighbors(n_neighbors=min(self.n_neighbors, len(x))).fit(
            x
        )
        self.y_ = np.asarray(y, float)
        self.weights_ = (
            np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight)
        )
        return self

    def predict(self, x):
        distance, indices = self.search_.kneighbors(x)
        weight = self.weights_[indices] / np.maximum(distance, 1e-8)
        return np.sum(weight * self.y_[indices], axis=1) / weight.sum(axis=1)


def macro_weights(groups):
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = 1 / counts[inverse]
    return weights * len(weights) / weights.sum()


def reg_metrics(y, prediction, groups, high):
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    if prediction.shape != y.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid predictions before clipping.")
    frame = pd.DataFrame({"group": groups, "y": y, "error": prediction - y})
    frame["absolute"] = abs(frame.error)
    frame["squared"] = frame.error**2
    frame["within"] = frame.absolute <= 1
    by = frame.groupby("group")
    severe = frame.loc[frame.y > high].copy()
    severe["miss"] = severe.error < -1
    return {
        "mae": float(by.absolute.mean().mean()),
        "rmse": float(np.sqrt(by.squared.mean().mean())),
        "within_one_fraction": float(by.within.mean().mean()),
        "bias": float(by.error.mean().mean()),
        "high_report_underestimate_over_one_fraction": float(
            severe.groupby("group").miss.mean().mean()
        )
        if len(severe)
        else None,
        "per_group_mae": {str(k): float(v) for k, v in by.absolute.mean().items()},
        "observations": len(y),
        "groups": int(by.ngroups),
    }


def regression_specs():
    """Small prespecified search, including the exact current forest settings."""
    specs = {
        "mean": [DummyRegressor()],
        "median": [DummyRegressor(strategy="median")],
        "ordinary_least_squares": [LinearRegression()],
        "ridge": [Ridge(alpha=a) for a in (0.1, 4, 40)],
        "lasso": [Lasso(alpha=a, max_iter=5000) for a in (0.01, 0.1)],
        "elastic_net": [
            ElasticNet(alpha=a, l1_ratio=0.5, max_iter=5000) for a in (0.01, 0.1)
        ],
        "bayesian_ridge": [BayesianRidge(fit_intercept=False)],
        "ard": [ARDRegression(fit_intercept=False)],
        "huber": [HuberRegressor(alpha=a, max_iter=1000) for a in (0.1, 4)],
        "linear_svr": [
            LinearSVR(C=c, dual="auto", max_iter=10000, random_state=SEED)
            for c in (0.1, 1)
        ],
        "svr_rbf": [SVR(C=c, epsilon=0.2) for c in (1, 4)],
        "svr_polynomial": [SVR(C=1, kernel="poly", degree=2, epsilon=0.2)],
        "kernel_ridge_rbf": [
            KernelRidge(alpha=a, kernel="rbf", gamma=0.1) for a in (1, 4)
        ],
        "weighted_knn": [WeightedNeighbours(k) for k in (5, 15)],
        "gaussian_process": [
            GaussianProcessRegressor(
                kernel=RationalQuadratic(), optimizer=None, alpha=0.5, random_state=SEED
            )
        ],
        "decision_tree": [
            DecisionTreeRegressor(max_depth=d, min_samples_leaf=3, random_state=SEED)
            for d in (3, 6)
        ],
        "random_forest_current": [
            RandomForestRegressor(
                n_estimators=250,
                max_depth=6,
                min_samples_leaf=3,
                random_state=SEED,
                n_jobs=1,
            )
        ],
        "random_forest_tuned": [
            RandomForestRegressor(
                n_estimators=250,
                max_depth=d,
                min_samples_leaf=leaf,
                random_state=SEED,
                n_jobs=1,
            )
            for d, leaf in [(3, 5), (None, 2)]
        ],
        "extra_trees": [
            ExtraTreesRegressor(
                n_estimators=250,
                max_depth=d,
                min_samples_leaf=3,
                random_state=SEED,
                n_jobs=1,
            )
            for d in (6, None)
        ],
        "gradient_boosting": [
            GradientBoostingRegressor(
                n_estimators=150,
                max_depth=d,
                learning_rate=0.04,
                min_samples_leaf=3,
                random_state=SEED,
            )
            for d in (2, 3)
        ],
        "hist_gradient_boosting": [
            HistGradientBoostingRegressor(
                max_iter=150,
                max_leaf_nodes=leaves,
                min_samples_leaf=5,
                l2_regularization=5,
                learning_rate=0.04,
                early_stopping=False,
                random_state=SEED,
            )
            for leaves in (7, 15)
        ],
        "adaboost": [
            AdaBoostRegressor(n_estimators=100, learning_rate=rate, random_state=SEED)
            for rate in (0.04, 0.2)
        ],
        "spline_ridge": [
            Pipeline(
                [
                    ("basis", SplineTransformer(n_knots=k, degree=3)),
                    ("ridge", Ridge(alpha=4)),
                ]
            )
            for k in (3, 5)
        ],
        "polynomial_ridge": [
            Pipeline(
                [
                    ("basis", PolynomialFeatures(degree=2, include_bias=False)),
                    ("ridge", Ridge(alpha=a)),
                ]
            )
            for a in (4, 40)
        ],
        "mlp": [
            MLPRegressor(
                hidden_layer_sizes=layers,
                solver="lbfgs",
                alpha=4,
                max_iter=1000,
                random_state=SEED,
            )
            for layers in ((16,), (32, 16))
        ],
    }
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    specs["catboost"] = [
        CatBoostRegressor(
            iterations=250,
            depth=d,
            learning_rate=0.04,
            l2_leaf_reg=5,
            random_seed=SEED,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
        for d in (3, 4)
    ]
    specs["xgboost"] = [
        XGBRegressor(
            n_estimators=250,
            max_depth=d,
            learning_rate=0.04,
            min_child_weight=0.25,
            reg_lambda=5,
            tree_method="hist",
            n_jobs=1,
            random_state=SEED,
        )
        for d in (2, 3)
    ]
    specs["lightgbm"] = [
        LGBMRegressor(
            n_estimators=250,
            num_leaves=leaves,
            min_child_samples=5,
            learning_rate=0.04,
            reg_lambda=5,
            verbosity=-1,
            n_jobs=1,
            random_state=SEED,
            deterministic=True,
            force_col_wise=True,
        )
        for leaves in (7, 15)
    ]
    return specs


def fit_regressor(template, x, y, groups):
    from sklearn.base import clone

    model = clone(template)
    weights = macro_weights(groups)
    scale = StandardScaler().fit(x, sample_weight=weights)
    z = scale.transform(x)
    center = float(np.average(y, weights=weights))
    if isinstance(model, (BayesianRidge, ARDRegression)):
        # Weighted least-squares likelihood, including weighted centering.
        model.fit(z * np.sqrt(weights)[:, None], (y - center) * np.sqrt(weights))
        offset = center
    elif isinstance(model, GaussianProcessRegressor):
        model.set_params(alpha=0.5 / weights)
        model.fit(z, y - center)
        offset = center
    elif isinstance(model, Pipeline):
        model.fit(z, y, ridge__sample_weight=weights)
        offset = 0
    else:
        model.fit(z, y, sample_weight=weights)
        offset = 0

    def predict(values):
        prediction = np.asarray(model.predict(scale.transform(values)), float) + offset
        if prediction.shape != (len(values),) or not np.isfinite(prediction).all():
            raise ValueError("Nonfinite or misaligned prediction.")
        return prediction

    return predict


def tune_regressor(candidates, x, y, groups, folds, bounds, high):
    scores = []
    for template in candidates:
        errors, notices, actuals, predictions, identities = [], [], [], [], []
        try:
            for train, validation in folds:
                with warnings.catch_warnings(record=True) as caught:
                    prediction = fit_regressor(
                        template, x[train], y[train], groups[train]
                    )(x[validation])
                notices.extend(str(w.message) for w in caught)
                actuals.extend(y[validation])
                predictions.extend(np.clip(prediction, *bounds))
                identities.extend(groups[validation])
                score = reg_metrics(
                    y[validation],
                    np.clip(prediction, *bounds),
                    groups[validation],
                    high,
                )
                errors.append(score["mae"])
            scores.append(
                {
                    "inner_mae": reg_metrics(actuals, predictions, identities, high)[
                        "mae"
                    ],
                    "fold_mae": errors,
                    "warnings": sorted(set(notices)),
                    "error": None,
                }
            )
        except Exception as exc:
            scores.append({"inner_mae": None, "error": f"{type(exc).__name__}: {exc}"})
    valid = [i for i, s in enumerate(scores) if s["inner_mae"] is not None]
    if not valid:
        return None, scores
    return min(valid, key=lambda i: (scores[i]["inner_mae"], i)), scores


def validate_split(train, test, groups, dates=None):
    if len(train) == 0 or len(test) == 0 or set(train) & set(test):
        raise ValueError("Training and testing must be nonempty and disjoint.")
    if dates is None:
        if set(groups[train]) & set(groups[test]):
            raise ValueError("Participant leakage across split.")
    elif not max(dates[train]) < min(dates[test]):
        raise ValueError("Football sessions are not strictly chronological.")


def evaluate_regression(name, x, y, groups, outer_folds, bounds, high, *, dates=None):
    specs = regression_specs()
    rows, diagnostics, selected_rows, continuous_rows = [], [], [], []
    for outer, (train, test) in enumerate(outer_folds):
        validate_split(train, test, groups, dates)
        if dates is None:
            inner = list(GroupKFold(3).split(x[train], y[train], groups[train]))
        else:
            if not max(dates[train]) < min(dates[test]):
                raise ValueError("Football outer sessions are not chronological.")
            inner = list(TimeSeriesSplit(n_splits=3).split(train))
        for a, b in inner:
            validate_split(train[a], train[b], groups, dates)
        family_predictions, choices = {}, []
        for family, candidates in specs.items():
            started = time.monotonic()
            best, scores = tune_regressor(
                candidates, x[train], y[train], groups[train], inner, bounds, high
            )
            info = {
                "outer_fold": outer,
                "family": family,
                "inner_candidates": scores,
                "selected_index": best,
            }
            if best is not None:
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        prediction = np.clip(
                            fit_regressor(
                                candidates[best], x[train], y[train], groups[train]
                            )(x[test]),
                            *bounds,
                        )
                    info["outer_fit_warnings"] = sorted(
                        {str(w.message) for w in caught}
                    )
                    family_predictions[family] = prediction
                    choices.append((scores[best]["inner_mae"], family, best))
                    for i, value in zip(test, prediction):
                        rows.append(
                            {
                                "family": family,
                                "outer_fold": outer,
                                "index": int(i),
                                "group": str(groups[i]),
                                "reported": float(y[i]),
                                "predicted": float(value),
                            }
                        )
                except Exception as exc:
                    info["outer_error"] = f"{type(exc).__name__}: {exc}"
            info["elapsed_seconds"] = round(time.monotonic() - started, 3)
            diagnostics.append(info)
        if not choices:
            raise ValueError("No valid candidate on outer fold.")
        _, family, best = min(choices)
        for i, value in zip(test, family_predictions[family]):
            selected_rows.append(
                {
                    "family": "inner_selected_strategy",
                    "selected_family": family,
                    "outer_fold": outer,
                    "index": int(i),
                    "group": str(groups[i]),
                    "reported": float(y[i]),
                    "predicted": float(value),
                }
            )
        # Mirror the current personal update policy, comparing to a family
        # selected only from the earlier calibration prefix, then held fixed.
        if dates is not None:
            history = list(train)
            for i in test:
                for label, template in [
                    ("continuous_current_rf", specs["random_forest_current"][0]),
                    ("continuous_inner_selected", specs[family][best]),
                    ("continuous_mean", specs["mean"][0]),
                ]:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        value = np.clip(
                            fit_regressor(
                                template, x[history], y[history], groups[history]
                            )(x[[i]])[0],
                            *bounds,
                        )
                    continuous_rows.append(
                        {
                            "family": label,
                            "selected_family": family
                            if label == "continuous_inner_selected"
                            else label,
                            "outer_fold": outer,
                            "index": int(i),
                            "group": str(groups[i]),
                            "reported": float(y[i]),
                            "predicted": float(value),
                            "latest_training_date": str(max(dates[history])),
                            "test_date": str(dates[i]),
                        }
                    )
                history.append(int(i))
        print(
            f"{name}: outer fold {outer + 1}/{len(outer_folds)} finished; inner selected {family}",
            flush=True,
        )

    def summarize(records):
        summaries = []
        for family, frame in pd.DataFrame(records).groupby("family"):
            coverage = set(frame["index"])
            expected = {int(i) for _, test in outer_folds for i in test}
            summaries.append(
                {
                    "family": family,
                    "complete_coverage": coverage == expected,
                    **reg_metrics(frame.reported, frame.predicted, frame.group, high),
                }
            )
        return sorted(summaries, key=lambda r: (not r["complete_coverage"], r["mae"]))

    return {
        "family_count": len(specs),
        "configurations": {k: [repr(v) for v in values] for k, values in specs.items()},
        "candidate_count": sum(map(len, specs.values())),
        "bounds": bounds,
        "high_report_threshold": high,
        "results": summarize(rows),
        "inner_selected_strategy": summarize(selected_rows),
        "continuous_results": summarize(continuous_rows) if continuous_rows else [],
        "diagnostics": diagnostics,
        "predictions": rows + selected_rows + continuous_rows,
        "outer_folds": [
            {"train_indices": a.tolist(), "test_indices": b.tolist()}
            for a, b in outer_folds
        ],
    }


def classifier_specs():
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    return {
        "majority_baseline": [DummyClassifier(strategy="prior")],
        "logistic": [LogisticRegression(C=c, max_iter=3000) for c in (0.1, 1)],
        "linear_svc": [
            LinearSVC(C=c, dual="auto", max_iter=10000, random_state=SEED)
            for c in (0.1, 1)
        ],
        "svc_rbf": [SVC(C=c) for c in (1, 4)],
        "gaussian_nb": [GaussianNB()],
        "lda": [LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")],
        "qda": [QuadraticDiscriminantAnalysis(reg_param=r) for r in (0.1, 0.5)],
        "decision_tree": [
            DecisionTreeClassifier(max_depth=d, min_samples_leaf=10, random_state=SEED)
            for d in (3, 6)
        ],
        "random_forest_current": [
            RandomForestClassifier(
                n_estimators=250,
                max_depth=6,
                min_samples_leaf=3,
                random_state=SEED,
                n_jobs=1,
            )
        ],
        "extra_trees": [
            ExtraTreesClassifier(
                n_estimators=250,
                max_depth=6,
                min_samples_leaf=3,
                random_state=SEED,
                n_jobs=1,
            )
        ],
        "gradient_boosting": [
            GradientBoostingClassifier(
                n_estimators=150, max_depth=2, learning_rate=0.04, random_state=SEED
            )
        ],
        "hist_gradient_boosting": [
            HistGradientBoostingClassifier(
                max_iter=150,
                max_leaf_nodes=15,
                l2_regularization=5,
                early_stopping=False,
                random_state=SEED,
            )
        ],
        "adaboost": [
            AdaBoostClassifier(n_estimators=100, learning_rate=0.1, random_state=SEED)
        ],
        "mlp": [
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                alpha=4,
                max_iter=600,
                early_stopping=False,
                random_state=SEED,
            )
        ],
        "catboost": [
            CatBoostClassifier(
                iterations=250,
                depth=4,
                learning_rate=0.04,
                l2_leaf_reg=5,
                thread_count=1,
                verbose=False,
                allow_writing_files=False,
                random_seed=SEED,
            )
        ],
        "xgboost": [
            XGBClassifier(
                n_estimators=250,
                max_depth=3,
                learning_rate=0.04,
                reg_lambda=5,
                n_jobs=1,
                random_state=SEED,
                tree_method="hist",
            )
        ],
        "lightgbm": [
            LGBMClassifier(
                n_estimators=250,
                num_leaves=15,
                min_child_samples=10,
                learning_rate=0.04,
                reg_lambda=5,
                n_jobs=1,
                random_state=SEED,
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
            )
        ],
    }


def balanced_training_indices(groups):
    """Same deterministic, equal-size runner subsample for every classifier.

    This also permits LDA/QDA (without sample_weight) on identical data. No test
    labels choose these rows; all test strides are retained.
    """
    rng = np.random.default_rng(SEED)
    count = min(np.sum(groups == g) for g in np.unique(groups))
    return np.sort(
        np.concatenate(
            [
                rng.choice(np.flatnonzero(groups == g), count, replace=False)
                for g in np.unique(groups)
            ]
        )
    )


def fit_classifier(template, x, y, groups):
    from sklearn.base import clone

    chosen = balanced_training_indices(groups)
    scaler = StandardScaler().fit(x[chosen])
    model = clone(template).fit(scaler.transform(x[chosen]), y[chosen])

    def predict(values):
        z = scaler.transform(values)
        hard = model.predict(z)
        score = (
            model.decision_function(z)
            if hasattr(model, "decision_function")
            else model.predict_proba(z)[:, 1]
        )
        if not np.isfinite(score).all():
            raise ValueError("Nonfinite classifier output.")
        return hard, score

    return predict


def class_metrics(y, hard, score, groups):
    per = []
    for g in np.unique(groups):
        mask = groups == g
        per.append(
            {
                "group": str(g),
                "balanced_accuracy": float(
                    balanced_accuracy_score(y[mask], hard[mask])
                ),
                "fatigued_sensitivity": float(
                    recall_score(y[mask], hard[mask], zero_division=0)
                ),
                "nonfatigued_sensitivity": float(
                    recall_score(y[mask], hard[mask], pos_label=0, zero_division=0)
                ),
                "auc": float(roc_auc_score(y[mask], score[mask])),
            }
        )
    return {
        **{
            key: float(np.mean([r[key] for r in per]))
            for key in per[0]
            if key != "group"
        },
        "per_runner": per,
        "observations": len(y),
        "runners": len(per),
    }


def evaluate_classification(x, y, groups):
    specs, rows, diagnostics, selected = classifier_specs(), [], [], []
    folds = list(GroupKFold(5).split(x, y, groups))
    for outer, (train, test) in enumerate(folds):
        validate_split(train, test, groups)
        inner = list(GroupKFold(3).split(x[train], y[train], groups[train]))
        for a, b in inner:
            validate_split(train[a], train[b], groups)
        available = []
        forecasts = {}
        for family, candidates in specs.items():
            scores = []
            for template in candidates:
                try:
                    actuals, hard_values, score_values, identities, notices = (
                        [],
                        [],
                        [],
                        [],
                        [],
                    )
                    for a, b in inner:
                        with warnings.catch_warnings(record=True) as caught:
                            hard, score = fit_classifier(
                                template, x[train[a]], y[train[a]], groups[train[a]]
                            )(x[train[b]])
                        actuals.extend(y[train[b]])
                        hard_values.extend(hard)
                        score_values.extend(score)
                        identities.extend(groups[train[b]])
                        notices.extend(str(w.message) for w in caught)
                    scores.append(
                        {
                            "inner_balanced_accuracy": class_metrics(
                                np.array(actuals),
                                np.array(hard_values),
                                np.array(score_values),
                                np.array(identities),
                            )["balanced_accuracy"],
                            "warnings": sorted(set(notices)),
                            "error": None,
                        }
                    )
                except Exception as exc:
                    scores.append(
                        {
                            "inner_balanced_accuracy": None,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
            valid = [
                i
                for i, s in enumerate(scores)
                if s["inner_balanced_accuracy"] is not None
            ]
            info = {"outer_fold": outer, "family": family, "inner_candidates": scores}
            if valid:
                best = max(
                    valid, key=lambda i: (scores[i]["inner_balanced_accuracy"], -i)
                )
                info["selected_index"] = best
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        hard, score = fit_classifier(
                            candidates[best], x[train], y[train], groups[train]
                        )(x[test])
                    info["outer_fit_warnings"] = sorted(
                        {str(w.message) for w in caught}
                    )
                    available.append((scores[best]["inner_balanced_accuracy"], family))
                    forecasts[family] = (hard, score)
                    for i, h, s in zip(test, hard, score):
                        rows.append(
                            {
                                "family": family,
                                "outer_fold": outer,
                                "index": int(i),
                                "runner": str(groups[i]),
                                "reported": int(y[i]),
                                "predicted": int(h),
                                "score": float(s),
                            }
                        )
                except Exception as exc:
                    info["outer_error"] = f"{type(exc).__name__}: {exc}"
            diagnostics.append(info)
        _, family = max(available)
        hard, score = forecasts[family]
        for i, h, s in zip(test, hard, score):
            selected.append(
                {
                    "family": "inner_selected_strategy",
                    "selected_family": family,
                    "outer_fold": outer,
                    "index": int(i),
                    "runner": str(groups[i]),
                    "reported": int(y[i]),
                    "predicted": int(h),
                    "score": float(s),
                }
            )
        print(
            f"UCD: outer fold {outer + 1}/5 finished; inner selected {family}",
            flush=True,
        )
    results = []
    for family, frame in pd.DataFrame(rows + selected).groupby("family"):
        results.append(
            {
                "family": family,
                "complete_coverage": len(frame) == len(y),
                **class_metrics(
                    frame.reported.to_numpy(),
                    frame.predicted.to_numpy(),
                    frame.score.to_numpy(),
                    frame.runner.to_numpy(),
                ),
            }
        )
    return {
        "family_count": len(specs),
        "configurations": {k: [repr(v) for v in values] for k, values in specs.items()},
        "candidate_count": sum(map(len, specs.values())),
        "feature_count": x.shape[1],
        "training_balance": "Each training fold subsamples every runner to the smallest runner's stride count, fixed seed, identical rows for all methods; all test strides retained.",
        "results": sorted(
            results, key=lambda r: (not r["complete_coverage"], -r["balanced_accuracy"])
        ),
        "diagnostics": diagnostics,
        "predictions": rows + selected,
        "outer_folds": [
            {"train_indices": a.tolist(), "test_indices": b.tolist()} for a, b in folds
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=["football", "bath", "ucd"], required=True)
    args = parser.parse_args()
    paths = {
        "football": ROOT / "data/public/soccermon-longitudinal/session-features.csv",
        "bath": ROOT / "data/public/running-real/bath-stage-rpe.csv",
        "ucd": ROOT / "data/public/running-real/running-accel-mag.csv",
    }
    source = paths[args.task]
    frame = pd.read_csv(source, header=None if args.task == "ucd" else "infer")
    if args.task == "football":
        frame = frame.sort_values(["player_id", "session_date"]).reset_index(drop=True)
        if frame.duplicated(["player_id", "session_date"]).any():
            raise ValueError("Duplicate football player/session keys.")
        folds = []
        for _, local in frame.groupby("player_id"):
            boundary = int(np.ceil(len(local) * 0.8))
            folds.append(
                (local.index[:boundary].to_numpy(), local.index[boundary:].to_numpy())
            )
        result = evaluate_regression(
            "Football",
            frame[FOOTBALL_INPUTS].to_numpy(float),
            frame.session_rpe_0_10.to_numpy(float),
            frame.player_id.to_numpy(),
            folds,
            (0, 10),
            6,
            dates=frame.session_date.to_numpy(),
        )
        result.update(
            {
                "target": "whole-session exertion 0–10, not live fatigue",
                "feature_names": FOOTBALL_INPUTS,
                "accepted_sessions": len(frame),
                "players": frame.player_id.nunique(),
                "protocol": "Personal models: first 80% sessions for training and three chronological inner folds; last 20% for outer testing. Continuous selected challenger and current RF predict then receive each answer.",
            }
        )
    elif args.task == "bath":
        x, y, groups = (
            frame[BATH_INPUTS].to_numpy(float),
            frame.rpe_6_20.to_numpy(float),
            frame.participant.to_numpy(),
        )
        result = evaluate_regression(
            "Bath", x, y, groups, list(GroupKFold(5).split(x, y, groups)), (6, 20), 16
        )
        result.update(
            {
                "target": "Borg exertion 6–20, not fatigue 0–10",
                "feature_names": BATH_INPUTS,
                "protocol": "5 outer participant-group folds; 3 inner participant-group folds; every runner held out once; equal runner influence in fits and metrics.",
            }
        )
    else:
        if not set(frame[1]).issubset({"F", "NF"}):
            raise ValueError("Unknown binary fatigue labels.")
        result = evaluate_classification(
            stride_features(frame.iloc[:, 2:].to_numpy(float)),
            (frame[1] == "F").astype(int).to_numpy(),
            frame[0].to_numpy(),
        )
        result.update(
            {
                "target": "Protocol-induced binary fatigue condition, not fatigue 0–10",
                "protocol": "5 outer runner-group folds; 3 inner runner-group folds; no runner crosses either split.",
            }
        )
    inventory = {}
    for path in [
        ROOT / "data/ai-training.sqlite3",
        ROOT / "data/integration/training.sqlite3",
    ]:
        with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as connection:
            inventory[str(path.relative_to(ROOT))] = {
                "sessions": connection.execute(
                    "SELECT count(*) FROM ai_sessions"
                ).fetchone()[0],
                "labeled_windows": connection.execute(
                    "SELECT count(*) FROM ai_windows WHERE reported_fatigue IS NOT NULL"
                ).fetchone()[0],
            }
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": args.task,
        "measured_inventory": inventory,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in [
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "catboost",
                "xgboost-cpu",
                "lightgbm",
            ]
        },
        "limitations": [
            "Exploratory reuse of previously analyzed public observations; no fresh prospective evidence.",
            "Only a limited prespecified parameter search, not all algorithms or possible configurations.",
            "No serving model or measured-player database is changed.",
            "The target and sensor inputs differ between these datasets and the live current-fatigue task.",
            "Football has five selected players; report-arrival times are unknown and earlier-session labels are assumed available before the next session.",
            "Nested selection separates tuning from outer labels; choosing the displayed best outer family afterwards still requires new independent confirmation.",
            "Gaussian-process weights act through observation noise; Bayesian/ARD use weighted centered likelihood; classifiers use identical runner-balanced training subsamples.",
            "Warnings and failures are recorded, not converted into zero error.",
        ],
        "not_tested": {
            "raw_sequence_CNN_LSTM_transformer": "No paired live-fatigue sequences or installed deep-learning runtime. UCD is evaluated with the established stride-summary input contract; raw-waveform architectures need a separate nested representation benchmark.",
            "TabPFN_and_other_pretrained_tabular_models": "External weights, access/license requirements and unverified pretraining overlap with reused public data; no pretrained benchmark run.",
            "online_drift_forests_reinforcement_learning": "No genuine live-fatigue stream or action/reward data to validate these different learning tasks; expanding batch adaptation is tested explicitly.",
            "clustering_anomaly_detection_LLMs": "Do not directly solve supervised numerical fatigue estimation; no comparable task error without a separately defined labeled pipeline.",
        },
        **result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for row in report["results"]:
        metric = "balanced_accuracy" if args.task == "ucd" else "mae"
        print(
            row["family"],
            metric,
            round(row[metric], 4),
            "complete",
            row["complete_coverage"],
            flush=True,
        )
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
