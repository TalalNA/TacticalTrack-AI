"""Independent causal-context and residual-model checks."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import LinearSVR

from tacticaltrack.history_models import (
    PRIOR_MEAN,
    HistoryResidualBlend,
    causal_session_context,
)


def recording(n=30, player="p1"):
    return pd.DataFrame(
        {
            "player_id": player,
            "session_id": [f"s{i}" for i in range(n)],
            "started_at": pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC"),
            "completed_at": pd.date_range(
                "2025-01-01T01:00", periods=n, freq="D", tz="UTC"
            ),
            "label_available_at": pd.date_range(
                "2025-01-01T02:00", periods=n, freq="D", tz="UTC"
            ),
            "report_0_10": np.arange(n) % 8 + 1.0,
            "distance": 100 + np.arange(n) * 10.0,
        }
    )


def test_context_matches_independent_oracle_and_ignores_current_future_answers():
    data = recording()
    q = data.iloc[[5]].drop(columns="report_0_10")
    actual = causal_session_context(data, q, ["distance"]).iloc[0]
    expected = [
        3,
        4,
        3,
        np.sqrt(2),
        5,
        23 / 24,
        (150 - 120) / np.std([100, 110, 120, 130, 140]),
    ]
    np.testing.assert_allclose(actual, expected)
    changed = data.copy()
    changed.loc[5:, "report_0_10"] = 10
    changed.loc[5:, "distance"] = 1e8
    pd.testing.assert_frame_equal(
        causal_session_context(data, q, ["distance"]),
        causal_session_context(changed, q, ["distance"]),
    )
    # The query's target is never read, even if deliberately invalid.
    q["report_0_10"] = np.inf
    np.testing.assert_allclose(
        causal_session_context(data, q, ["distance"]).iloc[0], expected
    )


def test_context_excludes_late_reports_same_session_and_other_players():
    data = recording()
    q = data.iloc[[6]]
    data.loc[0, "label_available_at"] = data.label_available_at.iloc[-1]
    other = recording(player="someone-else")
    other["report_0_10"] = 10
    context = causal_session_context(pd.concat([data, other]), q, ["distance"])
    assert context[PRIOR_MEAN].iloc[0] == 4
    assert context.prior_session_count.iloc[0] == 5
    early = causal_session_context(data, data.iloc[[1]], ["distance"])
    assert early.isna().all().all()
    # Duplicating reports within a session must not give it extra influence.
    duplicate = pd.concat([data, data.iloc[[2]]])
    pd.testing.assert_frame_equal(
        context, causal_session_context(duplicate, q, ["distance"])
    )


@pytest.mark.parametrize("invalid", ["timezone", "target", "missing", "time_order"])
def test_invalid_context_inputs_are_rejected(invalid):
    data = recording()
    if invalid == "timezone":
        data["started_at"] = data.started_at.dt.tz_localize(None)
    elif invalid == "target":
        data.loc[0, "report_0_10"] = np.inf
    elif invalid == "missing":
        data.loc[0, "distance"] = np.nan
    else:
        data.loc[1, "completed_at"] = data.completed_at.iloc[0]
    with pytest.raises(ValueError):
        causal_session_context(data, data.iloc[[-1]], ["distance"])


def test_centered_ensemble_matches_an_independent_residual_oracle_and_roundtrip(
    tmp_path,
):
    data = recording()
    context = causal_session_context(data, data, ["distance"])
    x = pd.concat([data[["distance"]], context], axis=1).dropna()
    y = data.loc[x.index, "report_0_10"].to_numpy()
    w = np.linspace(0.2, 1, len(x))
    model = clone(HistoryResidualBlend(n_estimators=7)).fit(x, y, sample_weight=w)
    mean = np.average(x, axis=0, weights=w)
    scale = np.sqrt(np.average((x.to_numpy() - mean) ** 2, axis=0, weights=w))
    scale[scale < 1e-12] = 1
    z = (x.to_numpy() - mean) / scale
    prior = x[PRIOR_MEAN].to_numpy()
    rf = RandomForestRegressor(
        n_estimators=7, max_depth=2, min_samples_leaf=8, random_state=42, n_jobs=1
    ).fit(z, y - prior, sample_weight=w)
    svr = LinearSVR(
        C=0.3,
        epsilon=0.05,
        loss="squared_epsilon_insensitive",
        dual="auto",
        tol=1e-5,
        max_iter=50000,
        random_state=42,
    ).fit(z, y - prior, sample_weight=w)
    oracle = 0.5 * np.clip(prior + rf.predict(z), 0, 10) + 0.5 * np.clip(
        prior + svr.predict(z), 0, 10
    )
    np.testing.assert_allclose(model.predict(x), oracle, atol=1e-12, rtol=0)
    explanation = model.explain(x.iloc[:1])
    assert explanation["prior_personal_mean_0_10"] == prior[0]
    assert explanation["base_prediction"] == pytest.approx(oracle[0])
    for name in ("random_forest", "linear_svr"):
        assert explanation["raw_component_predictions"][name] == pytest.approx(
            prior[0] + explanation["component_residuals"][name]
        )
    assert not explanation["is_shap"] and not explanation["causal_interpretation"]
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(joblib.load(path).predict(x), model.predict(x))
    with pytest.raises(ValueError, match="names"):
        model.predict(x[list(reversed(x.columns))])
    # A rejected fit cannot overwrite the already working state.
    with pytest.raises(ValueError):
        model.fit(x, np.full(len(x), np.nan), sample_weight=w)
    np.testing.assert_allclose(model.predict(x), oracle, atol=1e-12, rtol=0)


def test_residual_components_are_validated_before_clipping(monkeypatch):
    x = pd.DataFrame({PRIOR_MEAN: [3.0] * 20, "distance": np.arange(20)})
    model = HistoryResidualBlend(n_estimators=2).fit(x, np.full(20, 3.0))
    monkeypatch.setattr(model.forest_, "predict", lambda z: np.full(len(z), np.inf))
    with pytest.raises(ValueError):
        model.predict(x)
    monkeypatch.setattr(model.forest_, "predict", lambda z: np.full(len(z), -8.0))
    monkeypatch.setattr(model.linear_, "predict", lambda z: np.full(len(z), 1.0))
    np.testing.assert_array_equal(model.predict(x), np.full(len(x), 2.0))
