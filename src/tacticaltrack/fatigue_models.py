"""Numerical models for reported current fatigue, with explicit transfer targets.

Public session-exertion predictions are optional auxiliary model responses. A
supervised head must learn current fatigue from real local fatigue reports;
the public output is never itself a current-fatigue prediction or label.
"""

from datetime import datetime, timezone
from importlib.util import find_spec

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVR
from sklearn.utils.validation import check_is_fitted

from tacticaltrack.hardware import (
    ALL_HARDWARE_FEATURES,
    HARDWARE_FEATURE_VERSION,
    MOTION_FEATURES,
    PERSONAL_WORKLOAD_FEATURES,
)
from tacticaltrack.numerics import bounded_report_predictions, validate_feature_values
from tacticaltrack.recovery import RECOVERY_FEATURES

LEARNING_VERSION = 6
RF_SVR_BLEND = "rf_svr_50_50"
RECENT_BLEND = "rf_svr_recent_residual_v1"
CONTEXT_FEATURES = [
    "history_observed_s",
    "history_elapsed_s",
    "history_coverage_ratio",
    "history_distance_m",
    "history_high_speed_s",
    "history_speed_variation_mps",
    "recent_300s_mean_speed_mps",
    "recent_300s_stationary_ratio",
    *RECOVERY_FEATURES,
]
CORRECTION_FEATURES = [
    "mean_speed_mps",
    "mean_positive_acceleration_mps2",
    "mean_deceleration_mps2",
    "history_observed_s",
    "history_distance_m",
    "history_high_speed_s",
    "reported_total_distance_m",
    "window_sprint_time_s",
    "recent_300s_stationary_ratio",
]
PUBLIC_RESPONSE = "auxiliary_public_session_model_response"


class SessionScaler(TransformerMixin, BaseEstimator):
    """Stable weighted centering, including exactly constant context columns."""

    def fit(self, values, y=None, *, sample_weight=None):
        names = getattr(values, "columns", None)
        if names is not None:
            self.feature_names_in_ = np.asarray(names, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        values = np.asarray(values, float)
        if values.ndim != 2 or 0 in values.shape or not np.isfinite(values).all():
            raise ValueError("Scaling requires a nonempty finite feature matrix.")
        if sample_weight is None:
            sample_weight = np.ones(len(values))
        sample_weight = np.asarray(sample_weight, float)
        if (
            sample_weight.shape != (len(values),)
            or not np.isfinite(sample_weight).all()
            or (sample_weight <= 0).any()
        ):
            raise ValueError(
                "Scaling requires aligned finite positive session weights."
            )
        self.n_features_in_ = values.shape[1]
        self.mean_ = np.average(values, axis=0, weights=sample_weight)
        variance = np.average((values - self.mean_) ** 2, axis=0, weights=sample_weight)
        self.scale_ = np.sqrt(variance)
        self.scale_[self.scale_ < 1e-12] = 1.0
        return self

    def transform(self, values):
        names = getattr(values, "columns", None)
        if (
            names is not None
            and hasattr(self, "feature_names_in_")
            and list(names) != list(self.feature_names_in_)
        ):
            raise ValueError(
                "Scaling inputs must match fitted feature names and order."
            )
        values = np.asarray(values, float)
        if (
            values.ndim != 2
            or values.shape[1] != len(self.mean_)
            or not np.isfinite(values).all()
        ):
            raise ValueError(
                "Scaling inputs must match the fitted finite feature contract."
            )
        return (values - self.mean_) / self.scale_


class RandomForestSVRBlend(RegressorMixin, BaseEstimator):
    """Equal average of finite, individually bounded RF and Linear SVR scores.

    Both components see the same earlier rows, session weights and weighted
    scaler. This is the fixed research recipe, not an adaptive/oracle router.
    A failed component fails the whole fit/prediction: never silently change
    the promised 50/50 weights or substitute the other component's output.
    """

    def __init__(self, random_state=42):
        self.random_state = random_state

    @staticmethod
    def _raw_component(model, z):
        # z is standardized, so the hardware nonnegative-magnitude validator
        # must not be applied to this internal model representation.
        prediction = np.asarray(model.predict(z), float)
        if prediction.shape != (len(z),) or not np.isfinite(prediction).all():
            raise ValueError("A 50/50 component returned an invalid prediction.")
        return prediction

    @staticmethod
    def _bounded_component(model, z):
        return np.clip(RandomForestSVRBlend._raw_component(model, z), 0, 10)

    def fit(self, x, y, sample_weight=None):
        y = np.asarray(y, float)
        if (
            y.shape != (len(x),)
            or not np.isfinite(y).all()
            or ((y < 0) | (y > 10)).any()
        ):
            raise ValueError("The blend requires aligned genuine 0–10 answers.")
        scaler = SessionScaler().fit(x, sample_weight=sample_weight)
        z = scaler.transform(x)
        forest = RandomForestRegressor(
            n_estimators=250,
            max_depth=2,
            min_samples_leaf=8,
            random_state=self.random_state,
            n_jobs=1,
        ).fit(z, y, sample_weight=sample_weight)
        linear = LinearSVR(
            C=0.3,
            epsilon=0.05,
            loss="squared_epsilon_insensitive",
            dual="auto",
            max_iter=50000,
            tol=1e-5,
            random_state=self.random_state,
        ).fit(z, y, sample_weight=sample_weight)
        # Validate both independently before committing fitted state.
        self._bounded_component(forest, z)
        self._bounded_component(linear, z)
        self.scaler_, self.forest_, self.linear_ = scaler, forest, linear
        self.n_features_in_ = scaler.n_features_in_
        if hasattr(scaler, "feature_names_in_"):
            self.feature_names_in_ = scaler.feature_names_in_.copy()
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return self

    def raw_components(self, x):
        check_is_fitted(self, ["scaler_", "forest_", "linear_"])
        z = self.scaler_.transform(x)
        return (
            self._raw_component(self.forest_, z),
            self._raw_component(self.linear_, z),
        )

    def components(self, x):
        return tuple(np.clip(value, 0, 10) for value in self.raw_components(x))

    def prediction_diagnostics(self, x):
        forest, linear = self.raw_components(x)
        raw = {"random_forest": float(forest[0]), "linear_svr": float(linear[0])}
        bounded = {name: float(np.clip(value, 0, 10)) for name, value in raw.items()}
        return {
            "raw_component_predictions": raw,
            "component_predictions_0_10": bounded,
            "clipped_components": [
                name for name, value in raw.items() if value < 0 or value > 10
            ],
            "component_gap_0_10": abs(bounded["random_forest"] - bounded["linear_svr"]),
        }

    def predict(self, x):
        forest, linear = self.components(x)
        return 0.5 * forest + 0.5 * linear

    def recipe(self):
        return {
            "method": "fixed_equal_weight_prediction_average",
            "component_clipping": "reject_nonfinite_then_clip_each_to_0_10_before_average",
            "scaling": "same_session_weighted_training_means_and_standard_deviations",
            "components": [
                {
                    "algorithm": "random_forest",
                    "weight": 0.5,
                    "n_estimators": 250,
                    "max_depth": 2,
                    "min_samples_leaf": 8,
                    "random_state": self.random_state,
                },
                {
                    "algorithm": "linear_svr",
                    "weight": 0.5,
                    "C": 0.3,
                    "epsilon": 0.05,
                    "loss": "squared_epsilon_insensitive",
                    "dual": "auto",
                    "max_iter": 50000,
                    "tol": 1e-5,
                    "random_state": self.random_state,
                },
            ],
        }

    def explain(self, x):
        forest, linear = self.components(x)
        return {
            **self.recipe(),
            **self.prediction_diagnostics(x),
            "component_predictions_0_10": {
                "random_forest": float(forest[0]),
                "linear_svr": float(linear[0]),
            },
            "base_prediction": float(0.5 * forest[0] + 0.5 * linear[0]),
            "is_shap": False,
            "causal_interpretation": False,
        }


def algorithms():
    """Optional boosted trees compete; no algorithm is promoted by its name."""
    return [
        "random_forest",
        "ridge",
        RF_SVR_BLEND,
        *(["catboost"] if find_spec("catboost") else []),
        *(["xgboost"] if find_spec("xgboost") else []),
    ]


def estimator(algorithm):
    if algorithm in {RF_SVR_BLEND, RECENT_BLEND}:
        return RandomForestSVRBlend()
    if algorithm == "ridge":
        # Both steps are fitted using training-session weights. Keep scaling
        # inside the estimator so every inner fold gets an independent scaler.
        return Pipeline([("scale", SessionScaler()), ("ridge", Ridge(alpha=4.0))])
    if algorithm == "random_forest":
        return RandomForestRegressor(
            n_estimators=250, max_depth=6, min_samples_leaf=3, random_state=42, n_jobs=1
        )
    if algorithm == "catboost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            iterations=250,
            depth=4,
            learning_rate=0.04,
            loss_function="RMSE",
            l2_leaf_reg=5,
            random_seed=42,
            thread_count=1,
            verbose=False,
            allow_writing_files=False,
        )
    if algorithm == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.04,
            objective="reg:squarederror",
            tree_method="hist",
            min_child_weight=0.25,
            reg_lambda=5,
            random_state=42,
            n_jobs=1,
            verbosity=0,
        )
    raise ValueError(f"Unsupported fatigue algorithm: {algorithm}")


def fit_estimator(model, x, y, weights):
    if isinstance(model, Pipeline):
        return model.fit(
            x, y, scale__sample_weight=weights, ridge__sample_weight=weights
        )
    return model.fit(x, y, sample_weight=weights)


def tree_importances(model, names):
    """Only tree impurity diagnostics; linear coefficients are not importances."""
    values = getattr(model, "feature_importances_", None)
    if values is None:
        return {}
    values = np.asarray(values, float)
    if values.shape != (len(names),) or not np.isfinite(values).all():
        raise ValueError("Invalid model feature-importance vector.")
    return dict(zip(names, map(float, values)))


def session_weights(frame):
    """Each independent session has equal total weight, irrespective of packet count."""
    if frame.empty or frame[["player_id", "session_id"]].isna().any().any():
        raise ValueError("Session weighting requires nonempty identified sessions.")
    counts = frame.groupby(["player_id", "session_id"])["session_id"].transform("size")
    return 1.0 / counts.to_numpy(dtype=float)


def metrics(truth, prediction, frame):
    truth, prediction = np.asarray(truth, float), np.asarray(prediction, float)
    if (
        truth.shape != (len(frame),)
        or prediction.shape != truth.shape
        or not np.isfinite(truth).all()
        or not np.isfinite(prediction).all()
        or (truth < 0).any()
        or (truth > 10).any()
        or (prediction < 0).any()
        or (prediction > 10).any()
    ):
        raise ValueError(
            "Fatigue metrics require aligned finite 0–10 labels and predictions."
        )
    error = prediction - truth
    weights = session_weights(frame)
    high = truth > 6  # Project analysis bin, not a physiological or clinical threshold.
    return {
        "mae_0_10": float(np.average(np.abs(error), weights=weights)),
        "rmse_0_10": float(np.sqrt(np.average(error**2, weights=weights))),
        "within_one_point_fraction": float(
            np.average(np.abs(error) <= 1, weights=weights)
        ),
        "bias_0_10": float(np.average(error, weights=weights)),
        "high_fatigue_underestimated_by_over_one_fraction": float(
            np.average(error[high] < -1, weights=weights[high])
        )
        if high.any()
        else None,
        "high_fatigue_report_count": int(high.sum()),
        "session_count": int(
            frame[["player_id", "session_id"]].drop_duplicates().shape[0]
        ),
        "window_count": len(frame),
        "aggregation": "equal_weight_per_session",
    }


def validate_public_artifact(artifact):
    meta = artifact["metadata"]
    if (
        meta.get("task") != "session_exertion"
        or meta.get("target") != "session_rpe_0_10"
        or meta.get("hardware_feature_version") != HARDWARE_FEATURE_VERSION
        or not meta.get("beats_mean_baseline")
        or meta.get("data_origin", "measured") != "measured"
    ):
        raise ValueError(
            "Public transfer requires a compatible evaluated session-exertion artifact."
        )
    if not meta.get("feature_names") or len(set(meta["feature_names"])) != len(
        meta["feature_names"]
    ):
        raise ValueError("Public artifact has invalid numerical inputs.")
    _utc_instant(meta.get("trained_at_utc"))


def _utc_instant(value):
    """A public feature must have a known availability time, including its zone."""
    try:
        instant = datetime.fromisoformat(value)
    except (ValueError, TypeError) as error:
        raise ValueError(
            "Public model requires a valid timezone-aware trained_at_utc timestamp."
        ) from error
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise ValueError(
            "Public model requires a valid timezone-aware trained_at_utc timestamp."
        )
    return instant.astimezone(timezone.utc)


class FatigueRegressor:
    """A current-fatigue head, optionally with frozen public features and pooling.

    In shared mode the base sees OTHER players only. A regularized residual is
    fitted using this player's true labels. This avoids calibrating on the base's
    in-sample predictions of the same player. Calibration statistics never use the
    held-out session. Standalone candidates remain available to reject bad transfer.
    """

    def __init__(
        self, algorithm="random_forest", *, public_artifact=None, shared=False
    ):
        self.algorithm = algorithm
        self.public_artifact = public_artifact
        self.shared = shared
        if public_artifact is not None:
            validate_public_artifact(public_artifact)

    def _augment(self, frame):
        missing = set(self.feature_names_in_) - set(frame.columns)
        if missing:
            raise ValueError(
                f"Missing numerical inputs for fatigue/public transfer: {sorted(missing)}"
            )
        x = frame.loc[:, self.feature_names_in_].astype(float).copy()
        validate_feature_values(x)
        if self.public_artifact is not None:
            names = self.public_artifact["metadata"]["feature_names"]
            if set(names) - set(x):
                raise ValueError("Missing numerical inputs for frozen public transfer.")
            response = bounded_report_predictions(
                self.public_artifact["model"], x[names]
            )
            x[PUBLIC_RESPONSE] = response
        return x

    def fit(self, x, y, *, groups, donors=None):
        self.feature_names_in_ = list(x.columns)
        self.correction_ = None
        self.donor_rows_ = 0
        self.base_ = estimator(self.algorithm)
        local = self._augment(x)
        weights = session_weights(groups)
        if self.algorithm == RECENT_BLEND and (
            self.shared
            or self.public_artifact is not None
            or groups.player_id.nunique() != 1
        ):
            raise ValueError("Recent residuals require one local player.")
        if self.shared:
            if donors is None or donors.empty:
                raise ValueError(
                    "Shared training requires other players with real fatigue labels."
                )
            if set(donors.player_id) & set(groups.player_id):
                raise ValueError(
                    "The target player must be excluded from shared-base training."
                )
            # Optional modalities absent in donor data are excluded from the
            # shared base, without fabricating measurements for those players.
            self.base_columns_ = [
                n
                for n in self.feature_names_in_
                if n in donors and donors[n].notna().all()
            ]
            donor_x = donors[self.base_columns_].astype(float).copy()
            if self.public_artifact is not None:
                names = self.public_artifact["metadata"]["feature_names"]
                if set(names) - set(donor_x):
                    raise ValueError("Shared public transfer lacks donor measurements.")
                donor_x[PUBLIC_RESPONSE] = bounded_report_predictions(
                    self.public_artifact["model"], donor_x[names]
                )
                self.base_columns_.append(PUBLIC_RESPONSE)
            validate_feature_values(donor_x)
            fit_estimator(
                self.base_, donor_x, donors.fatigue_0_10, session_weights(donors)
            )
            self.donor_rows_ = len(donors)
            residual = np.asarray(y, float) - self.base_.predict(
                local[self.base_columns_]
            )
            self.correction_columns_ = [n for n in CORRECTION_FEATURES if n in local]
            self.scaler_ = SessionScaler().fit(
                local[self.correction_columns_], sample_weight=weights
            )
            z = self.scaler_.transform(local[self.correction_columns_])
            # Penalize the offset too: a small number of sessions cannot produce
            # an unrestricted player bias. Alpha is fixed before outer testing.
            z = np.column_stack([np.ones(len(z)), z])
            self.correction_ = Ridge(alpha=4.0, fit_intercept=False).fit(
                z, residual, sample_weight=weights
            )
        else:
            self.base_columns_ = list(local.columns)
            fit_estimator(self.base_, local, y, weights)
        if self.algorithm == RECENT_BLEND:
            # Estimate a recent shift from fitted residuals. Each session has
            # one vote regardless of the number of answers within it.
            times = groups.groupby("session_id").session_started_at
            starts = times.min()
            if (
                len(starts) < 3
                or starts.hasnans
                or starts.duplicated().any()
                or groups.session_started_at.isna().any()
                or (times.nunique() != 1).any()
            ):
                raise ValueError("Need three or more unambiguously ordered sessions.")
            self.recent_sessions_ = starts.sort_values().tail(3).index.tolist()
            mask = groups.session_id.isin(self.recent_sessions_).to_numpy()
            residuals = np.asarray(y, float)[mask] - self.base_.predict(
                local.iloc[mask]
            )
            self.recent_offset_ = 0.5 * float(
                np.average(residuals, weights=weights[mask])
            )
        self.model_feature_importance_ = tree_importances(
            self.base_, self.base_columns_
        )
        return self

    def components(self, x):
        local = self._augment(x)
        base = np.asarray(self.base_.predict(local[self.base_columns_]), float)
        return base, self._correction(local)

    def _correction(self, local):
        correction = np.full(len(local), getattr(self, "recent_offset_", 0.0))
        if self.correction_ is not None:
            z = self.scaler_.transform(local[self.correction_columns_])
            correction = self.correction_.predict(np.column_stack([np.ones(len(z)), z]))
        return correction

    def predict(self, x):
        base, correction = self.components(x)
        combined = base + correction
        if not np.isfinite(combined).all():
            raise ValueError("The fatigue model returned an invalid prediction.")
        return np.clip(combined, 0, 10)

    def prediction_diagnostics(self, x):
        details = {}
        if isinstance(self.base_, RandomForestSVRBlend):
            local = self._augment(x)
            details = self.base_.prediction_diagnostics(local[self.base_columns_])
            scores = details["component_predictions_0_10"]
            base = 0.5 * scores["random_forest"] + 0.5 * scores["linear_svr"]
            raw = float(base + self._correction(local)[0])
            if self.algorithm == RECENT_BLEND:
                details["recent_session_offset"] = self.recent_offset_
        else:
            base, correction = self.components(x)
            raw = float((base + correction)[0])
        if not np.isfinite(raw):
            raise ValueError("The fatigue model returned an invalid prediction.")
        return {
            **details,
            "raw_prediction": raw,
            "prediction_clipped": raw < 0 or raw > 10,
        }

    def explain(self, x):
        base, correction = self.components(x)
        linear = None
        if isinstance(self.base_, Pipeline):
            local = self._augment(x)[self.base_columns_]
            scaled = self.base_.named_steps["scale"].transform(local)
            regression = self.base_.named_steps["ridge"]
            contributions = scaled[0] * regression.coef_
            reconstructed = float(regression.intercept_ + contributions.sum())
            if not np.isclose(reconstructed, base[0], rtol=1e-10, atol=1e-10):
                raise ValueError(
                    "Linear explanation does not reconstruct the model output."
                )
            linear = {
                "method": "centered_linear_contributions",
                "output_scope": "unclipped_base_model_before_player_correction",
                "reference": "session_weighted_training_feature_means",
                "intercept": float(regression.intercept_),
                "contributions_0_10": dict(
                    zip(self.base_columns_, map(float, contributions))
                ),
                "reconstructed_base_prediction": reconstructed,
                "additivity_error": float(abs(reconstructed - base[0])),
                "is_shap": False,
                "causal_interpretation": False,
            }
        return {
            "available": True,
            "equation": (
                "fatigue(x) = clip(base_prediction + recent_session_offset, 0, 10)"
                if self.algorithm == RECENT_BLEND
                else "fatigue(x) = clip(0.5 * clip(RF(x), 0, 10) + 0.5 * clip(LinearSVR(x), 0, 10) + regularized_player_correction(x), 0, 10)"
                if isinstance(self.base_, RandomForestSVRBlend)
                else "fatigue(x) = clip(current_fatigue_head(x) + regularized_player_correction(x), 0, 10)"
            ),
            "base_prediction": float(base[0]),
            "player_correction": float(correction[0]),
            **(
                {"recent_session_offset": self.recent_offset_}
                if self.algorithm == RECENT_BLEND
                else {}
            ),
            "prediction_0_10": float(self.predict(x)[0]),
            "algorithm": self.algorithm,
            "shared_model": self.shared,
            "public_transfer_used": self.public_artifact is not None,
            "public_response_is_current_fatigue": False,
            "correction_features": getattr(self, "correction_columns_", []),
            "correction_coefficients_standardized": self.correction_.coef_.tolist()
            if self.correction_ is not None
            else [],
            "feature_importances": self.model_feature_importance_,
            "base_linear_explanation": linear,
            "base_ensemble_explanation": self.base_.explain(
                self._augment(x)[self.base_columns_]
            )
            if isinstance(self.base_, RandomForestSVRBlend)
            else None,
        }


def known_before(frame, cutoff):
    """No future completed sessions or retrospectively supplied labels."""
    if frame.empty:
        return frame
    return frame.loc[
        (
            pd.to_datetime(frame.session_completed_at, format="ISO8601", utc=True)
            < _utc_instant(cutoff)
        )
        & (
            pd.to_datetime(frame.label_available_at, format="ISO8601", utc=True)
            < _utc_instant(cutoff)
        )
    ]


def feature_columns(training):
    names = [
        n
        for n in [
            *ALL_HARDWARE_FEATURES,
            *PERSONAL_WORKLOAD_FEATURES,
            *CONTEXT_FEATURES,
        ]
        if n in training and training[n].notna().all()
    ]
    if set(MOTION_FEATURES) - set(names):
        raise ValueError("Training lacks mandatory numerical movement features.")
    return names


def fit_candidate(spec, training, columns, donors, public_artifact):
    algorithm, shared, transfer = spec
    x = training[columns].astype(float)
    validate_feature_values(x)
    if (
        not np.isfinite(x.to_numpy()).all()
        or not training.fatigue_0_10.between(0, 10).all()
    ):
        raise ValueError("Invalid fatigue features or labels.")
    if shared or transfer or algorithm in {"ridge", RF_SVR_BLEND, RECENT_BLEND}:
        model = FatigueRegressor(
            algorithm,
            shared=shared,
            public_artifact=public_artifact if transfer else None,
        )
        return model.fit(x, training.fatigue_0_10, groups=training, donors=donors)
    return fit_estimator(
        estimator(algorithm), x, training.fatigue_0_10, session_weights(training)
    )


def candidate_name(spec):
    algorithm, shared, transfer = spec
    return f"{algorithm}/{'shared_with_player_residual' if shared else 'personal'}/{'public_transfer' if transfer else 'local_only'}"


def _select_single_session(training, donors, public_artifact=None, *, measured=True):
    """Select on an INNER later session. The outer test is never used to tune.

    Feature availability is determined from inner training only. A candidate
    that cannot predict its inner validation inputs is ineligible, not patched
    using any outer-test information.
    """
    sessions = training.session_id.drop_duplicates().tolist()
    if len(sessions) < 3:
        raise ValueError(
            "At least three earlier sessions are needed for nested model selection."
        )
    validation = training.loc[training.session_id == sessions[-1]]
    cutoff = validation.session_started_at.min()
    if public_artifact is not None and _utc_instant(
        public_artifact["metadata"].get("trained_at_utc")
    ) >= _utc_instant(cutoff):
        # A public artifact trained after the simulated prediction time cannot
        # participate in a historical evaluation either.
        public_artifact = None
    earlier = known_before(training.loc[training.session_id != sessions[-1]], cutoff)
    if earlier.session_id.nunique() < 2 or len(earlier) < 5:
        raise ValueError(
            "Two earlier sessions with labels available before inner validation are required."
        )
    past_donors = known_before(donors, cutoff) if measured else donors.iloc[:0]
    columns = feature_columns(earlier)
    shared_ok = (
        len(past_donors) >= 20
        and past_donors[["player_id", "session_id"]].drop_duplicates().shape[0] >= 3
    )
    results, eligible = [], []
    for algorithm in algorithms() if measured else ["random_forest"]:
        for shared in [False, True] if shared_ok else [False]:
            for transfer in (
                [False, True] if public_artifact is not None and measured else [False]
            ):
                spec = (algorithm, shared, transfer)
                try:
                    model = fit_candidate(
                        spec, earlier, columns, past_donors, public_artifact
                    )
                    prediction = bounded_report_predictions(model, validation[columns])
                    score = metrics(validation.fatigue_0_10, prediction, validation)
                    results.append(
                        {
                            "candidate": candidate_name(spec),
                            "status": "evaluated",
                            **score,
                        }
                    )
                    eligible.append((score["mae_0_10"], spec))
                except Exception as error:
                    # CatBoost reports unusable (e.g. constant) feature tables
                    # with its own exception. Skip that candidate, not the RF
                    # fallback; programming and infrastructure failures surface.
                    expected = (ValueError,)
                    if algorithm == "catboost":
                        from catboost import CatBoostError

                        expected = (ValueError, CatBoostError)
                    elif algorithm == "xgboost":
                        from xgboost.core import XGBoostError

                        expected = (ValueError, XGBoostError)
                    if not isinstance(error, expected):
                        raise
                    results.append(
                        {
                            "candidate": candidate_name(spec),
                            "status": "unavailable",
                            "reason": str(error),
                        }
                    )
    if not eligible:
        raise ValueError("No candidate could be evaluated on the inner later session.")
    # Stable ties favor the simpler local-only model, listed first.
    selected = min(eligible, key=lambda item: item[0])[1]
    return selected, {
        "selection_protocol": "inner_later_session_then_untouched_outer_later_sessions",
        "inner_training_session_ids": earlier.session_id.drop_duplicates().tolist(),
        "inner_validation_session_ids": validation.session_id.drop_duplicates().tolist(),
        "inner_feature_names": columns,
        "candidate_results": results,
        "selected_candidate": candidate_name(selected),
        "available_algorithms": algorithms() if measured else ["random_forest"],
        "shared_candidates_available": shared_ok,
        "public_transfer_candidate_available": public_artifact is not None and measured,
    }


def select_candidate(training, donors, public_artifact=None, *, measured=True):
    """Compare on up to three forward, whole-session folds within outer training.

    Every candidate must succeed on the SAME folds. Refit all preprocessing on
    each fold's earlier records, and require labels/donors/public artifacts to
    have been available then. More windows in one session cannot dominate the
    aggregate. The final outer sessions are never passed to this function.
    """
    started = pd.to_datetime(training.session_started_at, format="ISO8601", utc=True)
    sessions = (
        training.assign(_started=started)
        .groupby("session_id", sort=False)
        ._started.min()
        .sort_values(kind="stable")
        .index.tolist()
    )
    if len(sessions) < 3:
        raise ValueError(
            "At least three earlier sessions are needed for nested model selection."
        )
    folds, unavailable_folds = [], []
    # Keep fitting bounded as a player's history grows. At the initial four
    # target sessions, outer training has three sessions and uses one inner fold.
    for end in range(len(sessions) - 1, 1, -1):
        prefix = pd.concat(
            [training.loc[training.session_id == s] for s in sessions[: end + 1]],
            ignore_index=True,
        )
        validation = prefix.loc[prefix.session_id == sessions[end]]
        earlier = known_before(
            prefix.loc[prefix.session_id != sessions[end]],
            validation.session_started_at.min(),
        )
        if earlier.session_id.nunique() < 2 or len(earlier) < 5:
            unavailable_folds.append(
                {
                    "validation_session_id": sessions[end],
                    "reason": "Insufficient earlier labels available at this historical cutoff.",
                }
            )
            continue
        _, report = _select_single_session(
            prefix, donors, public_artifact, measured=measured
        )
        folds.insert(0, report)
        if len(folds) == 3:
            break
    if not folds:
        raise ValueError(
            "Two earlier sessions with labels available before inner validation are required."
        )
    names = list(
        dict.fromkeys(
            r["candidate"] for fold in folds for r in fold["candidate_results"]
        )
    )
    results, eligible = [], []
    for name in names:
        rows = [
            next((r for r in fold["candidate_results"] if r["candidate"] == name), None)
            for fold in folds
        ]
        fold_scores = [
            {
                "validation_session_ids": fold["inner_validation_session_ids"],
                **(
                    row
                    or {
                        "status": "unavailable",
                        "reason": "Candidate unavailable at this historical cutoff.",
                    }
                ),
            }
            for fold, row in zip(folds, rows)
        ]
        if any(row is None or row["status"] != "evaluated" for row in rows):
            results.append(
                {
                    "candidate": name,
                    "status": "unavailable",
                    "reason": "Candidate could not be evaluated on every common forward fold: "
                    + "; ".join(
                        dict.fromkeys(
                            row.get("reason", "Unavailable at historical cutoff.")
                            if row
                            else "Unavailable at historical cutoff."
                            for row in rows
                            if row is None or row["status"] != "evaluated"
                        )
                    ),
                    "fold_scores": fold_scores,
                }
            )
            continue
        # Each fold validates exactly one independent session. Averaging their
        # MAEs/bias/fractions is session-balanced; RMSE averages squared errors.
        aggregate = {
            key: float(np.mean([row[key] for row in rows]))
            for key in ["mae_0_10", "within_one_point_fraction", "bias_0_10"]
        }
        high_weights = [
            row["high_fatigue_report_count"] / row["window_count"] for row in rows
        ]
        aggregate.update(
            rmse_0_10=float(np.sqrt(np.mean([row["rmse_0_10"] ** 2 for row in rows]))),
            high_fatigue_underestimated_by_over_one_fraction=float(
                sum(
                    (row["high_fatigue_underestimated_by_over_one_fraction"] or 0)
                    * weight
                    for row, weight in zip(rows, high_weights)
                )
                / sum(high_weights)
            )
            if sum(high_weights)
            else None,
            high_fatigue_report_count=sum(
                row["high_fatigue_report_count"] for row in rows
            ),
            session_count=len(rows),
            window_count=sum(row["window_count"] for row in rows),
            aggregation="equal_weight_per_session",
        )
        algorithm, shared, transfer = name.split("/")
        spec = (
            algorithm,
            shared == "shared_with_player_residual",
            transfer == "public_transfer",
        )
        results.append(
            {
                "candidate": name,
                "status": "evaluated",
                **aggregate,
                "fold_scores": fold_scores,
            }
        )
        eligible.append((aggregate["mae_0_10"], spec))
    if not eligible:
        raise ValueError("No candidate could be evaluated on all common forward folds.")
    selected = min(eligible, key=lambda item: item[0])[1]
    latest = folds[-1]
    return selected, {
        "selection_protocol": "inner_forward_sessions_then_untouched_outer_later_sessions",
        "inner_training_session_ids": latest["inner_training_session_ids"],
        # Retain the original single-fold summary keys for existing consumers.
        # All-fold data is explicit below; later folds may learn earlier folds.
        "inner_validation_session_ids": latest["inner_validation_session_ids"],
        "inner_all_validation_session_ids": [
            s for fold in folds for s in fold["inner_validation_session_ids"]
        ],
        "inner_fold_count": len(folds),
        "unavailable_inner_folds": unavailable_folds,
        "inner_folds": [
            {
                k: fold[k]
                for k in [
                    "inner_training_session_ids",
                    "inner_validation_session_ids",
                    "inner_feature_names",
                ]
            }
            for fold in folds
        ],
        "candidate_results": results,
        "selected_candidate": candidate_name(selected),
        "available_algorithms": latest["available_algorithms"],
        "shared_candidates_available": all(
            fold["shared_candidates_available"] for fold in folds
        ),
        "public_transfer_candidate_available": all(
            fold["public_transfer_candidate_available"] for fold in folds
        ),
    }
