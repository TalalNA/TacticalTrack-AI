"""Experimental causal history and residual models for a single report construct.

These models do not equate session exertion with current fatigue. A caller must
use genuine earlier answers of the same construct, with honest availability
times, and pass the existing independent promotion gates before serving them.
History inputs use an explicit versioned contract; existing artifacts are intact.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import LinearSVR
from sklearn.utils.validation import check_is_fitted

from tacticaltrack.fatigue_models import RandomForestSVRBlend, SessionScaler

SESSION_CONTEXT_VERSION = 1
PRIOR_MEAN = "prior_report_mean_0_10"


def causal_session_context(history, query, workload_columns, *, minimum_sessions=5):
    """Build player-relative inputs without reading any query answers.

    Metadata: player_id, session_id, started_at, completed_at, label_available_at,
    report_0_10. Query requires only player/session/start plus measured workload.
    All times must be timezone-aware. Each prior session contributes one mean,
    irrespective of its number of genuine reports. Insufficient context is NaN,
    never fabricated starting fatigue or zero workload.
    """
    if (
        not isinstance(minimum_sessions, (int, np.integer))
        or isinstance(minimum_sessions, bool)
        or minimum_sessions < 1
    ):
        raise ValueError("minimum_sessions must be a positive integer")
    if not workload_columns or len(set(workload_columns)) != len(workload_columns):
        raise ValueError("Expected unique measured workload columns")
    h, q = history.copy(), query.copy()
    for frame, fields in (
        (h, ("started_at", "completed_at", "label_available_at")),
        (q, ("started_at",)),
    ):
        for field in fields:
            values = [pd.Timestamp(value) for value in frame[field]]
            if any(pd.isna(t) or t.tzinfo is None for t in values):
                raise ValueError("History requires known timezone-aware ordering times")
            frame[field] = pd.to_datetime(values, utc=True)
        if frame[["player_id", "session_id"]].isna().any().any():
            raise ValueError("History requires identified players and sessions")
        measured = frame[list(workload_columns)].to_numpy(float)
        if not np.isfinite(measured).all() or (measured < 0).any():
            raise ValueError(
                "Measured workload must be finite, nonnegative and available"
            )
    reports = h.report_0_10.to_numpy(float)
    if not np.isfinite(reports).all() or ((reports < 0) | (reports > 10)).any():
        raise ValueError("History requires genuine finite 0–10 reports")
    if (h.completed_at < h.started_at).any():
        raise ValueError("A historical session cannot end before it starts")
    sessions = (
        h.groupby(["player_id", "session_id"], sort=True)
        .agg(
            {
                "started_at": "min",
                "completed_at": "max",
                "label_available_at": "max",
                "report_0_10": "mean",
                **{c: "mean" for c in workload_columns},
            }
        )
        .reset_index()
    )
    names = [
        PRIOR_MEAN,
        "prior_report_recent3_0_10",
        "prior_report_recent10_0_10",
        "prior_report_std_0_10",
        "prior_session_count",
        "days_since_previous_session",
        *[f"relative_{c}" for c in workload_columns],
    ]
    result = []
    for row in q.to_dict("records"):
        earlier = sessions.loc[
            sessions.player_id.eq(row["player_id"])
            & ~sessions.session_id.eq(row["session_id"])
            & (sessions.completed_at < row["started_at"])
            & (sessions.label_available_at < row["started_at"])
        ].sort_values(["completed_at", "session_id"])
        if len(earlier) < minimum_sessions:
            result.append([np.nan] * len(names))
            continue
        y = earlier.report_0_10
        values = [
            y.mean(),
            y.tail(3).mean(),
            y.tail(10).mean(),
            y.std(ddof=0),
            len(earlier),
            (row["started_at"] - earlier.completed_at.iloc[-1]).total_seconds() / 86400,
        ]
        for column in workload_columns:
            # A constant personal workload has unit scale; do not divide by zero.
            std = float(earlier[column].std(ddof=0))
            scale = std if std >= 1e-6 else 1.0
            values.append((float(row[column]) - float(earlier[column].mean())) / scale)
        result.append(values)
    return pd.DataFrame(result, columns=names, index=query.index, dtype=float)


class HistoryResidualBlend(RegressorMixin, BaseEstimator):
    """Learn deviations from the player's causal prior mean with RF and SVR.

    Each component reconstructs a 0–10 score before bounding and averaging.
    The prior mean is input context, not a replacement for a genuine target.
    """

    def __init__(self, random_state=42, n_estimators=250):
        self.random_state = random_state
        self.n_estimators = n_estimators

    def fit(self, x, y, sample_weight=None):
        y = np.asarray(y, float)
        if (
            y.shape != (len(x),)
            or not np.isfinite(y).all()
            or ((y < 0) | (y > 10)).any()
        ):
            raise ValueError("Expected aligned genuine 0–10 targets")
        self._prior(x)
        scaler = SessionScaler().fit(x, sample_weight=sample_weight)
        z = scaler.transform(x)
        residual = y - self._prior(x)
        forest = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=2,
            min_samples_leaf=8,
            random_state=self.random_state,
            n_jobs=1,
        ).fit(z, residual, sample_weight=sample_weight)
        linear = LinearSVR(
            C=0.3,
            epsilon=0.05,
            loss="squared_epsilon_insensitive",
            dual="auto",
            tol=1e-5,
            max_iter=50000,
            random_state=self.random_state,
        ).fit(z, residual, sample_weight=sample_weight)
        RandomForestSVRBlend._raw_component(forest, z)
        RandomForestSVRBlend._raw_component(linear, z)
        self.scaler_, self.forest_, self.linear_ = scaler, forest, linear
        self.n_features_in_ = scaler.n_features_in_
        self.feature_names_in_ = scaler.feature_names_in_.copy()
        return self

    @staticmethod
    def _prior(x):
        prior = x[PRIOR_MEAN].to_numpy(float)
        if not np.isfinite(prior).all() or ((prior < 0) | (prior > 10)).any():
            raise ValueError("Expected a finite causal prior report mean on 0–10")
        return prior

    def components(self, x):
        check_is_fitted(self, ("scaler_", "forest_", "linear_"))
        prior, z = self._prior(x), self.scaler_.transform(x)
        return tuple(
            np.clip(prior + RandomForestSVRBlend._raw_component(model, z), 0, 10)
            for model in (self.forest_, self.linear_)
        )

    def predict(self, x):
        forest, linear = self.components(x)
        return 0.5 * forest + 0.5 * linear

    def explain(self, x):
        """Expose the exact baseline/residual arithmetic for one prediction."""
        if len(x) != 1:
            raise ValueError("An explanation requires exactly one observation")
        check_is_fitted(self, ("scaler_", "forest_", "linear_"))
        prior, z = float(self._prior(x)[0]), self.scaler_.transform(x)
        residuals = {
            name: float(RandomForestSVRBlend._raw_component(model, z)[0])
            for name, model in (
                ("random_forest", self.forest_),
                ("linear_svr", self.linear_),
            )
        }
        raw = {name: prior + value for name, value in residuals.items()}
        bounded = {name: float(np.clip(value, 0, 10)) for name, value in raw.items()}
        return {
            "context_feature_version": SESSION_CONTEXT_VERSION,
            "prior_personal_mean_0_10": prior,
            "component_residuals": residuals,
            "raw_component_predictions": raw,
            "component_predictions_0_10": bounded,
            "component_weights": {"random_forest": 0.5, "linear_svr": 0.5},
            "base_prediction": 0.5 * bounded["random_forest"]
            + 0.5 * bounded["linear_svr"],
            "is_shap": False,
            "causal_interpretation": False,
        }
