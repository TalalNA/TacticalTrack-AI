"""Additional prespecified weighted tabular regressors on the fixed v2 suite.

Original 45-method predictions are retained separately with original provenance.
No outer label affects feature transforms, fitting, tuning or ensemble weights.
"""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import time
from pathlib import Path

import numpy as np
from benchmark_fatigue_suite import DEFAULT_DATA, evaluate_person
from fatigue_dataset import read_package
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import DotProduct, Matern
from sklearn.isotonic import IsotonicRegression
from sklearn.kernel_approximation import Nystroem, RBFSampler
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (
    Lars,
    LassoLars,
    LassoLarsIC,
    LogisticRegression,
    OrthogonalMatchingPursuit,
    Ridge,
    SGDRegressor,
    TweedieRegressor,
)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR, NuSVR
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "reports/fatigue-suite-expanded-model-comparison"


class WeightedSparse(RegressorMixin, BaseEstimator):
    """Centered square-root weighting for sparse least-squares path algorithms."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, x, y, sample_weight=None):
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight)
        self.center_ = np.average(x, axis=0, weights=w)
        self.offset_ = float(np.average(y, weights=w))
        self.model_ = clone(self.estimator)
        self.model_.fit(
            (x - self.center_) * np.sqrt(w[:, None]), (y - self.offset_) * np.sqrt(w)
        )
        return self

    def predict(self, x):
        return self.model_.predict(x - self.center_) + self.offset_


class WeightedPCR(RegressorMixin, BaseEstimator):
    def __init__(self, n_components=2, alpha=4):
        self.n_components = n_components
        self.alpha = alpha

    def fit(self, x, y, sample_weight=None):
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight)
        self.center_ = np.average(x, axis=0, weights=w)
        _, _, vt = np.linalg.svd(
            (x - self.center_) * np.sqrt(w[:, None]), full_matrices=False
        )
        self.components_ = vt[: min(self.n_components, len(vt))]
        self.model_ = Ridge(alpha=self.alpha).fit(
            (x - self.center_) @ self.components_.T, y, sample_weight=w
        )
        return self

    def predict(self, x):
        return self.model_.predict((x - self.center_) @ self.components_.T)


class OrdinalThreshold(RegressorMixin, BaseEstimator):
    """Fixed 0.5-point ordinal reduction, also applicable to continuous targets.

    Midpoint thresholds approximate the 0–10 severity-position expectation.
    Independent probabilities are monotonized before integration. No fitted
    discretization or test-derived thresholds; quantization is part of method.
    """

    def __init__(self, C=1):
        self.C = C

    def fit(self, x, y, sample_weight=None):
        self.models_ = []
        for threshold in np.arange(0.25, 10, 0.5):
            target = np.asarray(y) > threshold
            if target.min() == target.max():
                self.models_.append(float(target[0]))
            else:
                model = LogisticRegression(C=self.C, max_iter=1000, random_state=42)
                model.fit(x, target, sample_weight=sample_weight)
                self.models_.append(model)
        return self

    def predict(self, x):
        probs = np.array(
            [
                np.full(len(x), m) if isinstance(m, float) else m.predict_proba(x)[:, 1]
                for m in self.models_
            ]
        ).T
        return 0.5 * np.minimum.accumulate(probs, axis=1).sum(axis=1)


class WeightedVote(RegressorMixin, BaseEstimator):
    def __init__(self, estimators):
        self.estimators = estimators

    def fit(self, x, y, sample_weight=None):
        self.models_ = [
            clone(m).fit(x, y, sample_weight=sample_weight) for m in self.estimators
        ]
        return self

    def predict(self, x):
        return np.mean([m.predict(x) for m in self.models_], axis=0)


class WeightedRadius(RegressorMixin, BaseEstimator):
    def __init__(self, radius=1):
        self.radius = radius

    def fit(self, x, y, sample_weight=None):
        self.x_ = np.asarray(x)
        self.y_ = np.asarray(y)
        self.w_ = (
            np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight)
        )
        return self

    def predict(self, x):
        result = []
        for row in x:
            distance = np.linalg.norm(self.x_ - row, axis=1)
            keep = distance <= self.radius
            if not keep.any():
                keep[distance.argmin()] = True
            w = self.w_[keep] / np.maximum(distance[keep], 1e-8)
            result.append(np.average(self.y_[keep], weights=w))
        return np.array(result)


class IsotonicAverage(RegressorMixin, BaseEstimator):
    def fit(self, x, y, sample_weight=None):
        self.models_ = [
            IsotonicRegression(increasing="auto", out_of_bounds="clip").fit(
                x[:, j], y, sample_weight=sample_weight
            )
            for j in range(x.shape[1])
        ]
        return self

    def predict(self, x):
        return np.mean([m.predict(x[:, j]) for j, m in enumerate(self.models_)], axis=0)


def registry():
    from catboost import CatBoostRegressor
    from xgboost import XGBRegressor

    return {
        "least_angle_regression": [
            WeightedSparse(Lars(fit_intercept=False, n_nonzero_coefs=k)) for k in (1, 3)
        ],
        "lasso_lars": [
            WeightedSparse(LassoLars(alpha=a, fit_intercept=False)) for a in (0.01, 0.1)
        ],
        "lasso_lars_bic": [
            WeightedSparse(
                LassoLarsIC(criterion="bic", noise_variance=1, fit_intercept=False)
            )
        ],
        "orthogonal_matching_pursuit": [
            WeightedSparse(
                OrthogonalMatchingPursuit(n_nonzero_coefs=1, fit_intercept=False)
            )
        ],
        "principal_component_ridge": [
            WeightedPCR(n_components=k, alpha=4) for k in (1, 3)
        ],
        "gaussian_process_matern": [
            GaussianProcessRegressor(
                kernel=Matern(nu=n), optimizer=None, alpha=0.5, random_state=42
            )
            for n in (0.5, 1.5, 2.5)
        ],
        "gaussian_process_linear": [
            GaussianProcessRegressor(
                kernel=DotProduct(), optimizer=None, alpha=0.5, random_state=42
            )
        ],
        "nu_svr": [NuSVR(C=c, nu=0.5) for c in (1, 4)],
        "svr_sigmoid": [SVR(kernel="sigmoid", C=c, epsilon=0.2) for c in (0.1, 1)],
        "rbf_random_features": [
            Pipeline(
                [
                    ("basis", RBFSampler(gamma=g, n_components=100, random_state=42)),
                    ("ridge", Ridge(alpha=4)),
                ]
            )
            for g in (0.01, 0.1)
        ],
        "nystrom_rbf": [
            Pipeline(
                [
                    ("basis", Nystroem(gamma=0.1, n_components=30, random_state=42)),
                    ("ridge", Ridge(alpha=a)),
                ]
            )
            for a in (1, 4)
        ],
        "kernel_ridge_laplacian": [
            KernelRidge(alpha=a, kernel="laplacian", gamma=0.1) for a in (1, 4)
        ],
        "bagging_ridge": [
            BaggingRegressor(
                Ridge(alpha=4), n_estimators=100, random_state=42, n_jobs=1
            )
        ],
        "random_forest_absolute": [
            RandomForestRegressor(
                n_estimators=250,
                criterion="absolute_error",
                max_depth=6,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=1,
            )
        ],
        "extra_trees_absolute": [
            ExtraTreesRegressor(
                n_estimators=250,
                criterion="absolute_error",
                max_depth=6,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=1,
            )
        ],
        "catboost_absolute": [
            CatBoostRegressor(
                loss_function="MAE",
                iterations=250,
                depth=d,
                learning_rate=0.04,
                l2_leaf_reg=5,
                thread_count=1,
                random_seed=42,
                allow_writing_files=False,
                verbose=False,
            )
            for d in (3, 4)
        ],
        "xgboost_absolute": [
            XGBRegressor(
                objective="reg:absoluteerror",
                n_estimators=250,
                max_depth=3,
                learning_rate=0.04,
                min_child_weight=0.25,
                reg_lambda=5,
                n_jobs=1,
                tree_method="hist",
                random_state=42,
            )
        ],
        "gradient_boosting_absolute": [
            GradientBoostingRegressor(
                loss="absolute_error",
                n_estimators=150,
                max_depth=2,
                min_samples_leaf=3,
                learning_rate=0.04,
                random_state=42,
            )
        ],
        "hist_boosting_poisson": [
            HistGradientBoostingRegressor(
                loss="poisson",
                max_iter=150,
                max_leaf_nodes=7,
                min_samples_leaf=5,
                early_stopping=False,
                random_state=42,
            )
        ],
        "tweedie_compound": [
            TweedieRegressor(power=1.5, alpha=a, max_iter=500) for a in (1, 10)
        ],
        "mlp_adam": [
            MLPRegressor(
                hidden_layer_sizes=(16,),
                solver="adam",
                alpha=a,
                max_iter=2500,
                early_stopping=False,
                random_state=42,
            )
            for a in (1, 4)
        ],
        "ordinal_threshold_logit": [OrdinalThreshold(C=c) for c in (0.1, 1)],
        "sgd_epsilon_insensitive": [
            SGDRegressor(
                loss="epsilon_insensitive",
                epsilon=0.2,
                alpha=a,
                max_iter=3000,
                tol=1e-5,
                random_state=42,
            )
            for a in (0.001, 0.1)
        ],
        "adaboost_exponential": [
            AdaBoostRegressor(
                estimator=DecisionTreeRegressor(max_depth=3),
                n_estimators=100,
                loss="exponential",
                learning_rate=0.04,
                random_state=42,
            )
        ],
        "radius_neighbours": [WeightedRadius(radius=r) for r in (1, 3)],
        "isotonic_additive_average": [IsotonicAverage()],
        "voting_linear_kernel": [
            WeightedVote(
                [
                    Ridge(alpha=4),
                    SVR(C=1),
                    SGDRegressor(alpha=0.1, max_iter=3000, tol=1e-5, random_state=42),
                ]
            )
        ],
        "voting_tree_kernel": [
            WeightedVote(
                [
                    Ridge(alpha=4),
                    SVR(C=1),
                    ExtraTreesRegressor(
                        n_estimators=250,
                        max_depth=6,
                        min_samples_leaf=3,
                        random_state=42,
                        n_jobs=1,
                    ),
                ]
            )
        ],
    }


def run(args):
    data, schema = read_package(args.dataset)
    models = registry()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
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
    inputs = [
        Path(__file__),
        Path(__file__).with_name("benchmark_fatigue_suite.py"),
        Path(__file__).with_name("fatigue_dataset.py"),
        Path(args.dataset) / "observations.csv",
        Path(args.dataset) / "schema.json",
    ]
    fingerprint = hashlib.sha256(
        b"".join(p.read_bytes() for p in inputs)
        + json.dumps(versions, sort_keys=True).encode()
    ).hexdigest()
    provenance = dict(
        fingerprint=fingerprint,
        versions=versions,
        families={f: [str(c) for c in configs] for f, configs in models.items()},
        tracks=list(schema["tracks"]),
    )
    (out / f"provenance-{args.track}.json").write_text(json.dumps(provenance, indent=2))
    local = data.loc[data.track_id.eq(args.track) & data.benchmark_eligible]
    for profile, columns in schema["tracks"][args.track]["feature_profiles"].items():
        for participant, person in local.groupby("participant_id"):
            dest = (
                out
                / "checkpoints"
                / args.track
                / profile
                / f"{participant.replace('/', '_')}.json"
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            if (
                dest.exists()
                and json.loads(dest.read_text()).get("fingerprint") == fingerprint
            ):
                continue
            start = time.monotonic()
            result = evaluate_person(
                person, schema["tracks"][args.track], columns, models
            )
            payload = dict(
                fingerprint=fingerprint,
                track=args.track,
                profile=profile,
                participant=participant,
                results=result,
                seconds=time.monotonic() - start,
            )
            temp = dest.with_suffix(".tmp")
            temp.write_text(json.dumps(payload, indent=2, allow_nan=False))
            temp.replace(dest)
            print(
                f"DONE {args.track} {profile} {participant}: {sum('prediction_native' in r for r in result.values())}/{len(models)} methods {payload['seconds']:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=str(DEFAULT_DATA))
    parser.add_argument("--output", default=str(DEFAULT_OUT / "additional-runs"))
    parser.add_argument("--track", required=True)
    run(parser.parse_args())
