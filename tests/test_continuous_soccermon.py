"""Causal adaptation controls; artificial fixtures never enter real runs."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location(
    "continuous_benchmark", SCRIPTS / "benchmark_continuous_soccermon.py"
)
benchmark = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(SCRIPTS))
try:
    spec.loader.exec_module(benchmark)
finally:
    sys.path.pop(0)


def fixture_sessions():
    frame = pd.DataFrame({name: np.zeros(20) for name in benchmark.INPUTS})
    frame["player_id"] = "fixture"
    frame["session_date"] = pd.date_range("2020-01-01", periods=20).strftime("%Y-%m-%d")
    frame["session_rpe_0_10"] = np.arange(20) % 10
    return frame


def mean_predictor(history, next_features, bases):
    assert list(next_features.columns) == benchmark.INPUTS
    return {"personal/mean": float(history.session_rpe_0_10.mean())}


def test_prediction_is_made_before_current_answer_and_answer_only_changes_later_predictions():
    frame = fixture_sessions()
    first = benchmark.simulate_player(frame, {}, mean_predictor)
    changed = frame.copy()
    changed.loc[2, "session_rpe_0_10"] = 9
    after = benchmark.simulate_player(changed, {}, mean_predictor)
    assert first[0]["predicted"] == after[0]["predicted"] == 0.5
    assert first[0]["reported"] == 2 and after[0]["reported"] == 9
    assert first[1]["predicted"] == 1
    assert after[1]["predicted"] == pytest.approx(10 / 3)
    assert first[0]["training_sessions_before_prediction"] == 2
    assert first[0]["residual_actual_minus_prediction"] == 1.5
    assert first[0]["absolute_error_0_10"] == 1.5
    assert first[0]["available_training_sessions_after_feedback"] == 3
    assert all(r["latest_personal_training_date"] < r["session_date"] for r in first)
    pd.testing.assert_frame_equal(frame, fixture_sessions())


def test_last_source_entry_is_predicted_scored_and_added_to_available_history():
    frame = fixture_sessions()
    rows = benchmark.simulate_player(frame, {}, mean_predictor)
    assert len(rows) == 18
    assert rows[-1]["session_date"] == frame.session_date.iloc[-1]
    assert rows[-1]["training_sessions_before_prediction"] == 19
    assert rows[-1]["available_training_sessions_after_feedback"] == 20
    assert rows[-1]["absolute_error_0_10"] == abs(
        rows[-1]["reported"] - rows[-1]["predicted"]
    )


def test_later_answers_cannot_change_any_forecast_up_to_their_own_session():
    frame = fixture_sessions()
    before = benchmark.simulate_player(frame, {}, mean_predictor)
    frame.loc[10:, "session_rpe_0_10"] = 10
    after = benchmark.simulate_player(frame, {}, mean_predictor)
    assert [r["predicted"] for r in before[:9]] == [r["predicted"] for r in after[:9]]


def test_expanding_history_forecasts_equal_independent_refits_at_fifty_percent_start():
    frame = fixture_sessions()
    rows = benchmark.simulate_player(frame, {}, mean_predictor)
    by_date = {r["session_date"]: r["predicted"] for r in rows}
    for i in range(10, len(frame)):
        independent = mean_predictor(
            frame.iloc[:i], frame.iloc[[i]][benchmark.INPUTS], {}
        )["personal/mean"]
        assert by_date[frame.iloc[i].session_date] == independent


def test_checkpoint_resume_is_identical_to_uninterrupted_simulation():
    frame = fixture_sessions()
    full = benchmark.simulate_player(frame, {}, mean_predictor)
    resumed = benchmark.simulate_player(frame, {}, mean_predictor, previous=full[:5])
    assert full == resumed
    with pytest.raises(ValueError, match="consecutive"):
        benchmark.simulate_player(frame, {}, mean_predictor, previous=full[1:5])


def test_current_report_is_rejected_as_a_predictor_input():
    frame = fixture_sessions()
    with pytest.raises(ValueError, match="unlabeled"):
        benchmark.predict_next(
            frame.iloc[:2], frame.iloc[[2]][benchmark.INPUTS + ["session_rpe_0_10"]], {}
        )


def test_nonfinite_forecast_does_not_become_a_valid_clipped_score():
    with pytest.raises(ValueError, match="Invalid"):
        benchmark.simulate_player(
            fixture_sessions(), {}, lambda *args: {"fixture": float("inf")}
        )


def test_paired_comparison_requires_same_observations_and_actual_answers():
    rows = benchmark.simulate_player(fixture_sessions(), {}, mean_predictor)
    same = benchmark.compare_rows(rows, rows)
    assert same["paired"][0]["mae_change"] == 0
    with pytest.raises(ValueError, match="coverage"):
        benchmark.compare_rows(rows, rows[:-1])
    altered = [dict(r) for r in rows]
    altered[0]["reported"] = 9
    with pytest.raises(ValueError, match="ground-truth"):
        benchmark.compare_rows(rows, altered)
