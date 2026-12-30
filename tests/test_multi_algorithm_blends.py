"""Blends remain convex, causal, weighted and comparable to serving RF/SVR."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from test_blend_sensitivity import person

from tacticaltrack.fatigue_models import RandomForestSVRBlend

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location(
    "multi_algorithm_blends", SCRIPTS / "benchmark_multi_algorithm_blends.py"
)
benchmark = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(SCRIPTS))
try:
    spec.loader.exec_module(benchmark)
finally:
    sys.path.pop(0)


def test_blend_uses_declared_convex_weights_and_rejects_invalid_components():
    parts = {"a": np.array([2.0, 10]), "b": np.array([8.0, 0])}
    np.testing.assert_allclose(
        benchmark.blend(parts, {"a": 0.25, "b": 0.75}), [6.5, 2.5]
    )
    for weights in ({"a": 0.5}, {"a": -1, "b": 2}, {"a": np.nan, "b": 1}):
        with pytest.raises(ValueError):
            benchmark.blend(parts, weights)
    for invalid in (np.array([np.inf, 1]), np.array([11.0, 1]), np.array([[2.0], [1]])):
        with pytest.raises(ValueError):
            benchmark.blend({**parts, "a": invalid}, {"a": 0.5, "b": 0.5})
    with pytest.raises(ValueError, match="shapes"):
        benchmark.blend({**parts, "a": np.array([1.0])}, {"a": 0.5, "b": 0.5})


def test_candidate_registry_contains_all_pairs_and_triples_without_duplicate_recipes():
    families = [f"family{i}" for i in range(12)]
    candidates = benchmark.candidates(families)
    assert len(candidates) == 1883
    assert sum(len(c) == 2 for c in candidates) == 66 * 5
    assert sum(len(c) == 3 for c in candidates) == 220 * 7
    for candidate in candidates:
        assert sum(candidate.values()) == pytest.approx(1)
        assert all(v > 0 for v in candidate.values())


def test_actual_model_families_accept_session_weights_and_finite_predictions():
    frame, columns = person()
    specs, unavailable = benchmark.registry()
    requested = [(family, configs[0]) for family, configs in specs.items()]
    output = benchmark.component_forecasts(
        frame.iloc[:16], frame.iloc[16:], columns, requested
    )
    assert len(output) == len(specs)
    assert not (set(specs) & set(unavailable))
    for prediction in output.values():
        assert prediction.shape == (2,)
        assert np.isfinite(prediction).all()
        assert ((prediction >= 0) & (prediction <= 10)).all()


def test_current_blend_matches_production_oracle():
    frame, columns = person()
    training, query = frame.iloc[:16], frame.iloc[16:]
    registry, _ = benchmark.registry()
    request = [
        (family, registry[family][0]) for family in ("random_forest", "linear_svr")
    ]
    forecasts = benchmark.component_forecasts(training, query, columns, request)
    prediction = benchmark.blend(
        {
            family: forecasts[benchmark.component_key(family, params)]
            for family, params in request
        },
        {"random_forest": 0.5, "linear_svr": 0.5},
    )
    oracle = RandomForestSVRBlend().fit(
        training[columns],
        training.target_native,
        sample_weight=benchmark.weights(training),
    )
    np.testing.assert_allclose(
        prediction, oracle.predict(query[columns]), atol=1e-12, rtol=0
    )


def test_tuning_never_reads_answers_at_or_after_common_cutoff(monkeypatch):
    frame, columns = person()
    specs = {"ridge": [{"alpha": 4}]}

    def causal_components(training, query, names, requested):
        return {
            benchmark.component_key(family, p): np.full(
                len(query), training.target_native.mean()
            )
            for family, p in requested
        }

    monkeypatch.setattr(benchmark, "component_forecasts", causal_components)
    cutoff = frame.session_order_start.iloc[14]
    original = benchmark.tune_person(frame, columns, specs, cutoff)
    changed = frame.copy()
    changed.loc[14:, "target_native"] = 0
    assert benchmark.tune_person(changed, columns, specs, cutoff) == original


def test_parameter_choices_equalize_people_and_can_differ_per_person():
    tunings = []
    for name, errors in (("a", [1, 3]), ("b", [4, 1])):
        tunings.append(
            {
                "participant": name,
                "trials": [
                    {
                        "family": "ridge",
                        "parameters": {"alpha": alpha},
                        "mae": error,
                        "mse": error**2,
                    }
                    for alpha, error in zip((1, 4), errors, strict=True)
                ],
            }
        )
    shared, personal, _ = benchmark.choose_components(
        tunings, {"ridge": [{"alpha": 1}, {"alpha": 4}]}
    )
    assert shared["ridge"] == {"alpha": 4}
    assert personal["a"]["ridge"] == {"alpha": 1}
    assert personal["b"]["ridge"] == {"alpha": 4}


def test_replay_reveals_current_answer_only_after_every_policy(monkeypatch):
    frame, columns = person()

    def causal_components(training, query, names, requested):
        return {
            benchmark.component_key(family, p): np.full(
                len(query), training.target_native.mean()
            )
            for family, p in requested
        }

    monkeypatch.setattr(benchmark, "component_forecasts", causal_components)
    plans = {"one": {"components": {"ridge": {"alpha": 4}}, "weights": {"ridge": 1}}}
    original = benchmark.replay_person(frame, columns, plans)
    changed = frame.copy()
    changed.loc[16, "target_native"] = 0
    updated = benchmark.replay_person(changed, columns, plans)
    before = [
        r["prediction_native"] for r in original["forecasts"] if r["policy"] == "one"
    ]
    after = [
        r["prediction_native"] for r in updated["forecasts"] if r["policy"] == "one"
    ]
    assert before[0] == after[0] and before[1] != after[1]
    assert original["audit"][0]["training_ids"] == frame.sample_id.iloc[:16].tolist()


def test_blend_choices_use_earlier_forecasts_and_ignore_outer_answers():
    frame, _ = person()
    validation = frame.iloc[12:16]
    y = validation.target_native.to_numpy(float)
    specs = {"random_forest": [{}], "linear_svr": [{}], "ridge": [{}]}
    trials = []
    for family, offset in (
        ("random_forest", 0.1),
        ("linear_svr", -0.1),
        ("ridge", 0.5),
    ):
        trials.append(
            {
                "family": family,
                "parameters": {},
                "mae": abs(offset),
                "mse": offset**2,
                "prediction": (y + offset).tolist(),
            }
        )
    tuning = [
        {
            "participant": "p",
            "validation_ids": validation.sample_id.tolist(),
            "trials": trials,
        }
    ]
    original = benchmark.select_plans(
        tuning, frame.set_index("sample_id", drop=False), specs
    )
    changed = frame.copy()
    changed.loc[changed.split.eq("test"), "target_native"] = 0
    assert (
        benchmark.select_plans(
            tuning, changed.set_index("sample_id", drop=False), specs
        )
        == original
    )
    plans = original[0]["p"]
    assert plans["global_best_pair"]["weights"] == {
        "random_forest": 0.5,
        "linear_svr": 0.5,
    }
    assert (
        plans["personal_best_pair"]["weights"] == plans["global_best_pair"]["weights"]
    )


def test_failed_component_is_rejected_instead_of_changing_blend(monkeypatch):
    frame, columns = person()

    class Invalid:
        def fit(self, *args, **kwargs):
            return self

        def predict(self, query):
            return np.full(len(query), np.inf)

    monkeypatch.setattr(benchmark, "make_model", lambda family, parameters: Invalid())
    with pytest.raises(ValueError, match="component"):
        benchmark.component_forecasts(
            frame.iloc[:16], frame.iloc[16:], columns, [("ridge", {})]
        )
