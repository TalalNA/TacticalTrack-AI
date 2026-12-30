"""Independent checks for exact structural equivalence in the exhaustive search."""

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from search_forest_structure import candidate_groups, canonical


def test_integer_grid_is_fully_accounted_for():
    groups = candidate_groups(max_unique=71, leaf_limit=78, depth_limit=153)
    assert sum(groups.values()) == 78 * 154
    assert canonical(None, 3, 71, 78) == (22, 3)
    assert canonical(6, 3, 71, 78) == (6, 3)
    assert canonical(153, 78, 71, 78) == (1, 78)


def test_grouped_forests_match_with_ties_duplicate_features_and_nontrivial_queries():
    rng = np.random.default_rng(24)
    n = 25
    base = rng.integers(0, 5, size=(n, 2)).astype(float)
    x = np.c_[base, base[:, 0], np.ones(n)]
    y = rng.integers(0, 4, size=n).astype(float)
    query = np.vstack([x, rng.normal(size=(7, 4))])

    def fit(depth, leaf):
        return RandomForestRegressor(
            n_estimators=17,
            max_depth=depth,
            min_samples_leaf=leaf,
            random_state=42,
            n_jobs=1,
        ).fit(x, y)

    probe = fit(1, 1)
    maximum = max(len(np.unique(indices)) for indices in probe.estimators_samples_)
    tested = 0
    for leaf in [1, 2, 3, 4, 5, 8, 10, 13, 30]:
        for depth in [1, 2, 3, 5, 10, 24, None]:
            rep = canonical(depth, leaf, maximum, 30)
            if rep == (depth, leaf):
                continue
            a, b = fit(depth, leaf), fit(*rep)
            np.testing.assert_array_equal(a.predict(query), b.predict(query))
            for ta, tb in zip(a.estimators_, b.estimators_, strict=True):
                np.testing.assert_array_equal(ta.tree_.feature, tb.tree_.feature)
                np.testing.assert_array_equal(ta.tree_.threshold, tb.tree_.threshold)
                np.testing.assert_array_equal(ta.tree_.value, tb.tree_.value)
            tested += 1
    assert tested >= 20


def test_depth_bound_holds_for_every_bootstrap_tree():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(31, 5))
    y = rng.normal(size=31)
    for leaf in [1, 2, 4, 7, 12, 32]:
        forest = RandomForestRegressor(
            n_estimators=17, min_samples_leaf=leaf, random_state=42
        ).fit(x, y)
        for tree, indices in zip(
            forest.estimators_, forest.estimators_samples_, strict=True
        ):
            count = len(np.unique(indices))
            bound = 0 if count < 2 * leaf else count // leaf - 1
            assert tree.tree_.max_depth <= bound
