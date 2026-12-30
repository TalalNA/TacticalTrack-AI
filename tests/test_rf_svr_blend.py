"""Production blend arithmetic, weighting, failure boundaries and migration gates."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import LinearSVR

from tacticaltrack.fatigue_models import RF_SVR_BLEND, RandomForestSVRBlend


def values():
    rng = np.random.default_rng(12)
    x = pd.DataFrame(
        {
            "speed": rng.uniform(0.1, 7, 32),
            "distance": rng.uniform(10, 900, 32),
            "constant": np.full(32, 30.0),
        }
    )
    y = np.clip(1 + x.speed.to_numpy() * 0.7 + x.distance.to_numpy() * 0.001, 0, 10)
    weights = np.r_[np.full(8, 1 / 8), np.full(24, 1 / 24)]
    return x, y, weights


def test_blend_matches_independent_weighted_component_oracle_and_roundtrip(tmp_path):
    x, y, w = values()
    model = clone(RandomForestSVRBlend()).fit(x, y, sample_weight=w)
    mean = np.average(x, axis=0, weights=w)
    std = np.sqrt(np.average((x.to_numpy() - mean) ** 2, axis=0, weights=w))
    std[std < 1e-12] = 1
    z = (x.to_numpy() - mean) / std
    rf = RandomForestRegressor(
        n_estimators=250, max_depth=2, min_samples_leaf=8, random_state=42, n_jobs=1
    ).fit(z, y, sample_weight=w)
    svr = LinearSVR(
        C=0.3,
        epsilon=0.05,
        loss="squared_epsilon_insensitive",
        dual="auto",
        tol=1e-5,
        max_iter=50000,
        random_state=42,
    ).fit(z, y, sample_weight=w)
    expected = 0.5 * np.clip(rf.predict(z), 0, 10) + 0.5 * np.clip(
        svr.predict(z), 0, 10
    )
    np.testing.assert_allclose(model.scaler_.mean_, mean, rtol=0, atol=1e-12)
    np.testing.assert_allclose(model.predict(x), expected, rtol=0, atol=1e-12)
    path = tmp_path / "blend.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(joblib.load(path).predict(x), model.predict(x))
    explanation = model.explain(x.iloc[:1])
    p = explanation["component_predictions_0_10"]
    assert explanation["base_prediction"] == pytest.approx(
        0.5 * p["random_forest"] + 0.5 * p["linear_svr"]
    )
    assert [c["weight"] for c in explanation["components"]] == [0.5, 0.5]
    assert not hasattr(model, "feature_importances_")


def test_each_component_is_checked_and_clipped_before_averaging(monkeypatch):
    x, y, w = values()
    model = RandomForestSVRBlend().fit(x, y, sample_weight=w)
    query = x.iloc[:2]
    monkeypatch.setattr(model.forest_, "predict", lambda z: np.array([-2.0, 12.0]))
    monkeypatch.setattr(model.linear_, "predict", lambda z: np.array([4.0, 4.0]))
    np.testing.assert_array_equal(model.predict(query), [2.0, 7.0])
    monkeypatch.setattr(model.linear_, "predict", lambda z: np.full(len(z), np.inf))
    with pytest.raises(ValueError, match="component"):
        model.predict(query)
    monkeypatch.setattr(model.linear_, "predict", lambda z: np.zeros((len(z), 1)))
    with pytest.raises(ValueError, match="component"):
        model.predict(query)


def test_missing_features_order_and_invalid_labels_are_rejected():
    x, y, w = values()
    model = RandomForestSVRBlend().fit(x, y, sample_weight=w)
    with pytest.raises(ValueError, match="feature names"):
        model.predict(x[list(reversed(x.columns))])
    missing = x.copy()
    missing.loc[0, "speed"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        model.predict(missing)
    for invalid in [np.full(len(y), np.nan), np.full(len(y), 11.0)]:
        with pytest.raises(ValueError, match="answers"):
            model.fit(x, invalid, sample_weight=w)
    with pytest.raises(ValueError, match="weights"):
        model.fit(x, y, sample_weight=np.zeros(len(y)))


def test_failed_component_refit_preserves_previous_fitted_state(monkeypatch):
    import tacticaltrack.fatigue_models as module

    x, y, w = values()
    model = RandomForestSVRBlend().fit(x, y, sample_weight=w)
    before = model.predict(x)

    class Broken:
        def __init__(self, **kwargs):
            pass

        def fit(self, *args, **kwargs):
            raise ValueError("failed linear component")

    monkeypatch.setattr(module, "LinearSVR", Broken)
    with pytest.raises(ValueError, match="failed linear"):
        model.fit(x, 10 - y, sample_weight=w)
    np.testing.assert_array_equal(model.predict(x), before)


def test_existing_rf_migration_requires_a_new_session_and_incumbent_gate(
    tmp_path, monkeypatch
):
    from sklearn.dummy import DummyRegressor
    from test_personal_learning import add_session, url

    import tacticaltrack.personal_learning as module
    from tacticaltrack.ai_store import AIStore
    from tacticaltrack.personal_learning import (
        CONTINUOUS_BLEND,
        CONTINUOUS_RF,
        PersonalLearner,
    )

    store = AIStore(url(tmp_path / "migration.sqlite3"))
    legacy = PersonalLearner(store, tmp_path / "models", learning_policy=CONTINUOUS_RF)
    for i in range(4):
        add_session(store, "7", f"s-{i}")
    assert legacy.train_player("7")["status"] == "activated"
    version = store.active_model("7")["version"]
    legacy.close()
    learner = PersonalLearner(store, tmp_path / "models")
    try:
        assert learner.learning_policy == CONTINUOUS_BLEND
        assert learner.train_player("7")["status"] == "waiting_for_new_session"
        assert store.active_model("7")["version"] == version
        calls = []

        def bad_candidate(spec, training, columns, donors, public):
            calls.append(spec)
            return DummyRegressor(strategy="constant", constant=10).fit(
                training[columns], training.fatigue_0_10
            )

        monkeypatch.setattr(module, "fit_candidate", bad_candidate)
        add_session(store, "7", "new-comparison")
        result = learner.train_player("7")
        assert result["status"] == "rejected"
        assert calls == [(RF_SVR_BLEND, False, False)]
        assert store.active_model("7")["version"] == version
        assert (
            learner.active_artifact("7")["metadata"]["learning_policy"] == CONTINUOUS_RF
        )
    finally:
        learner.close()
        store.close()
