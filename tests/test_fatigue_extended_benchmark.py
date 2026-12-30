"""Independent mathematical checks for new weighted regression adapters."""

import sys
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Lars, Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_fatigue_extended import (
    OrdinalThreshold,
    WeightedPCR,
    WeightedRadius,
    WeightedSparse,
    WeightedVote,
)


def test_sparse_one_feature_matches_weighted_least_squares_oracle():
    x = np.array([[0.0], [1.0], [2.0], [4.0]])
    y = np.array([1.0, 2.0, 3.0, 9.0])
    w = np.array([0.1, 0.1, 1.0, 1.0])
    fit = WeightedSparse(Lars(n_nonzero_coefs=1, fit_intercept=False)).fit(
        x, y, sample_weight=w
    )
    design = np.c_[np.ones(len(x)), x]
    coefficients = np.linalg.lstsq(
        design * np.sqrt(w[:, None]), y * np.sqrt(w), rcond=None
    )[0]
    np.testing.assert_allclose(fit.predict(x), design @ coefficients, atol=1e-10)


def test_full_weighted_pca_preserves_ridge_predictions():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(20, 3))
    y = rng.normal(size=20)
    w = rng.uniform(0.1, 2, size=20)
    pca = WeightedPCR(n_components=3, alpha=4).fit(x, y, sample_weight=w)
    expected = Ridge(alpha=4).fit(x, y, sample_weight=w)
    np.testing.assert_allclose(pca.predict(x), expected.predict(x), atol=1e-10)


def test_votes_preserve_component_session_weights_and_clone():
    x = np.arange(4.0)[:, None]
    y = np.array([1.0, 2.0, 3.0, 9.0])
    w = np.array([0.1, 0.1, 1.0, 1.0])
    vote = clone(WeightedVote([DummyRegressor(), Ridge(alpha=4)])).fit(
        x, y, sample_weight=w
    )
    expected = (
        np.average(y, weights=w) + Ridge(alpha=4).fit(x, y, sample_weight=w).predict(x)
    ) / 2
    np.testing.assert_allclose(vote.predict(x), expected)


def test_ordinal_probabilities_bound_expected_score_and_handle_constant_thresholds():
    x = np.arange(5.0)[:, None]
    y = np.array([0.0, 2.5, 5.0, 7.5, 10.0])
    model = clone(OrdinalThreshold(C=1)).fit(x, y, sample_weight=np.ones(5))
    p = model.predict(np.array([[-100.0], [2.0], [100.0]]))
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 10)).all()
    assert np.all(np.diff(p) >= 0)
    constant = OrdinalThreshold().fit(x, np.full(5, 2.5))
    np.testing.assert_allclose(constant.predict(x), 2.5)


def test_radius_neighbour_empty_ball_uses_only_nearest_earlier_answer():
    model = WeightedRadius(radius=0.01).fit(
        np.array([[0.0], [1.0]]),
        np.array([2.0, 9.0]),
        sample_weight=np.array([1.0, 0.1]),
    )
    np.testing.assert_allclose(model.predict(np.array([[-100.0], [100.0]])), [2.0, 9.0])
