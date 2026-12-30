"""Causal routing and bounded combinations; current answers are unavailable."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_adaptive_expert_mix import (
    POLICIES,
    SENSOR_CONTEXT,
    context_vector,
    route,
)


def test_context_ignores_current_answer_and_keeps_unknown_history_missing():
    row = pd.Series({k: float(i + 1) for i, k in enumerate(SENSOR_CONTEXT)})
    row["target_native"] = 0.0
    a = context_vector(
        row, np.array([2.0, 4.0, 6.0]), np.empty((0, 3)), np.empty(0), 20
    )
    row["target_native"] = 10.0
    b = context_vector(
        row, np.array([2.0, 4.0, 6.0]), np.empty((0, 3)), np.empty(0), 20
    )
    np.testing.assert_equal(a, b)
    assert np.isnan(a[15:18]).all()


def test_recent_selector_changes_only_after_a_resolved_error_is_added():
    p = np.tile([0.0, 1.0, 100.0], (12, 1))
    y = np.zeros(12)
    x = np.zeros((12, 2))
    q = np.array([2.0, 7.0, 9.0])
    before, w = route("recent_winner_10", p, y, x, q, np.zeros(2))
    assert before == 2.0 and w.tolist() == [1.0, 0.0, 0.0]
    p = np.vstack([p, [10.0, 0.0, 100.0]])
    y = np.r_[y, 0.0]
    x = np.vstack([x, [0.0, 0.0]])
    after, w = route("recent_winner_10", p, y, x, q, np.zeros(2))
    assert after == 7.0 and w.tolist() == [0.0, 1.0, 0.0]


def test_every_route_is_bounded_and_does_not_modify_prior_data():
    rng = np.random.default_rng(8)
    p = rng.uniform(0, 10, size=(25, 3))
    y = rng.uniform(0, 10, size=25)
    x = rng.normal(size=(25, 5))
    x[:, 0] = np.nan
    q = np.array([2.0, 4.0, 8.0])
    qc = np.array([1e9, 2.0, 3.0, 4.0, 5.0])
    before_p = p.copy()
    before_y = y.copy()
    before_x = x.copy()
    for policy in POLICIES:
        value, w = route(policy, p, y, x, q, qc)
        assert 2 <= value <= 8 and np.isfinite(value)
        assert (w >= 0).all() and np.isclose(w.sum(), 1)
    for policy in ["context_hard", "context_soft"]:
        a, wa = route(policy, p, y, x, q, qc)
        qc2 = qc.copy()
        qc2[0] = -1e9
        b, wb = route(policy, p, y, x, q, qc2)
        assert a == b
        np.testing.assert_array_equal(wa, wb)
    np.testing.assert_array_equal(p, before_p)
    np.testing.assert_array_equal(y, before_y)
    np.testing.assert_equal(x, before_x)


def test_convex_weights_use_truth_backed_past_forecasts():
    rng = np.random.default_rng(42)
    y = rng.uniform(0, 5, size=24)
    p = np.c_[y + rng.uniform(1, 3, size=24), y + rng.uniform(4, 5, size=24), y]
    value, w = route(
        "convex_past_blend",
        p,
        y,
        np.zeros((24, 1)),
        np.array([3.0, 4.0, 5.0]),
        np.zeros(1),
    )
    assert value == 5.0
    np.testing.assert_array_equal(w, [0.0, 0.0, 1.0])


def test_context_features_are_declared_real_source_inputs():
    import json

    root = Path(__file__).resolve().parents[1]
    spec = json.loads(
        (root / "data/benchmarks/fatigue-suite-v2/schema.json").read_text()
    )["tracks"]["soccermon_session_rpe"]
    assert set(SENSOR_CONTEXT).issubset(spec["feature_profiles"]["motion"])
    assert all("target" not in name and "report" not in name for name in SENSOR_CONTEXT)
