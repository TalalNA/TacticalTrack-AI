"""Opposite-bias selection must be causal and must not manufacture a side."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_blend_sensitivity import person

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location(
    "opposite_bias_blends", SCRIPTS / "benchmark_opposite_bias_blends.py"
)
benchmark = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(SCRIPTS))
try:
    spec.loader.exec_module(benchmark)
finally:
    sys.path.pop(0)


def test_direction_requires_both_signed_bias_and_majority_direction():
    assert benchmark.direction(benchmark.mean_stats([2, 2, 2, -1], [1] * 4)) == "over"
    assert (
        benchmark.direction(benchmark.mean_stats([-2, -2, -2, 1], [1] * 4)) == "under"
    )
    assert benchmark.direction(benchmark.mean_stats([10, -1, -1], [1] * 3)) == "neither"
    assert benchmark.direction(benchmark.mean_stats([-10, 1, 1], [1] * 3)) == "neither"


def test_analytic_cancellation_and_invalid_sides():
    weight = benchmark.cancellation_weight(2, -1)
    assert weight == pytest.approx(1 / 3)
    assert weight * 2 + (1 - weight) * -1 == pytest.approx(0)
    for a, b in [(0, -1), (1, 1), (-1, -2), (np.inf, -1)]:
        with pytest.raises(ValueError, match="opposite"):
            benchmark.cancellation_weight(a, b)


def synthetic_context():
    a = json.dumps(["above", {}], sort_keys=True)
    b = json.dumps(["below", {}], sort_keys=True)
    return [
        {
            "participant": "p",
            "truth": np.full(4, 5.0),
            "weights": np.full(4, 0.25),
            "predictions": {a: np.array([7, 7, 7, 4]), b: np.array([4, 4, 4, 7])},
        }
    ]


def test_zero_bias_does_not_necessarily_minimize_absolute_error():
    selected = benchmark.select(synthetic_context())
    assert selected["qualifying_pairs"] == 1
    equal = selected["choices"]["equal"]
    cancel = selected["choices"]["cancel_bias"]
    assert equal["mae"] == 0.5
    assert cancel["bias"] == pytest.approx(0, abs=1e-12)
    assert cancel["mae"] == pytest.approx(0.75)
    assert cancel["error_correlation"] == pytest.approx(-1)
    assert cancel["opposite_side_error_fraction"] == 1


def test_absent_opposite_pair_is_unavailable_not_fabricated():
    context = synthetic_context()
    context[0]["predictions"] = {k: np.full(4, 4.0) for k in context[0]["predictions"]}
    selected = benchmark.select(context)
    assert selected["over_candidates"] == 0
    assert selected["qualifying_pairs"] == 0
    assert all(value is None for value in selected["choices"].values())


def test_same_algorithm_configurations_are_not_used_as_different_families():
    context = synthetic_context()
    predictions = list(context[0]["predictions"].values())
    context[0]["predictions"] = {
        json.dumps(["same", {"id": i}], sort_keys=True): p
        for i, p in enumerate(predictions)
    }
    assert benchmark.select(context)["qualifying_pairs"] == 0


def test_context_selection_ignores_later_and_outer_answers():
    frame, _ = person()
    q = frame.iloc[12:16]
    tuning = {
        "participant": "p",
        "validation_ids": q.sample_id.tolist(),
        "trials": [
            {"family": "a", "parameters": {}, "prediction": q.target_native.tolist()}
        ],
        "folds": [
            {
                "training_ids": frame.sample_id.iloc[:12].tolist(),
                "validation_ids": q.sample_id.tolist(),
            }
        ],
    }
    before = benchmark.screen(
        benchmark.contexts([tuning], frame.set_index("sample_id", drop=False))
    )
    changed = frame.copy()
    changed.loc[16:, "target_native"] = 0
    after = benchmark.screen(
        benchmark.contexts([tuning], changed.set_index("sample_id", drop=False))
    )
    assert before == after


def test_no_personal_pair_falls_back_explicitly_on_identical_reports():
    frame, columns = person()
    unavailable = {"choices": {"equal": None, "tuned_mae": None, "cancel_bias": None}}
    refs = pd.DataFrame(
        [
            {"sample_id": sid, "policy": policy, "prediction_native": value}
            for sid in frame.sample_id.iloc[16:]
            for policy, value in [("current_rf_svr", 5.0), ("global_best_triple", 6.0)]
        ]
    )
    audits = [
        {
            "training_ids": frame.sample_id.iloc[:end].tolist(),
            "forecast_ids": [frame.sample_id.iloc[end]],
        }
        for end in (16, 17)
    ]
    replay = benchmark.replay(
        frame,
        unavailable,
        unavailable,
        {"component_forecasts": [], "audit": audits},
        refs,
        columns,
    )
    personal = [r for r in replay["forecasts"] if r["policy"].startswith("personal_")]
    assert len(personal) == 6
    assert all(
        r["fallback_no_qualifying_pair"] and r["prediction_native"] == 5
        for r in personal
    )
    assert replay["new_component_fits"] == 0
