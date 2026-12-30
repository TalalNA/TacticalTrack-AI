"""Coach-intent and spatial evidence tests; fixtures are not player data."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from tacticaltrack.api import create_app
from tacticaltrack.coaching import (
    Assignment,
    CoachInstruction,
    Feedback,
    Policy,
    Settings,
    TrackSample,
    positioning,
)
from tacticaltrack.tactical_advice import tactical_advice


def config(objective="maintain_width", **goal_updates):
    goal = {
        "instruction_id": "wing-job",
        "instruction": "Stay in the assigned wide lane.",
        "objective": objective,
        **goal_updates,
    }
    return Settings(
        player={"player_id": "7", "height_cm": 180, "weight_kg": 75},
        assignment={
            "role": "Right winger",
            "x_min_m": 40,
            "x_max_m": 80,
            "y_min_m": 0,
            "y_max_m": 15,
            "instructions": [goal],
        },
    )


def points(x=60, y=34, accuracy=1, duration=30):
    return [
        TrackSample(
            timestamp_s=t,
            speed_kmh=18,
            total_distance_km=t * 0.005,
            linear_acceleration_mps2=0,
            x_m=x,
            y_m=y,
            gps_accuracy_m=accuracy,
        )
        for t in range(duration + 1)
    ]


def evaluate(settings, samples=None, **kwargs):
    return tactical_advice(
        settings, samples or points(), kwargs.pop("feedback", Feedback()), **kwargs
    )


def test_width_advice_uses_coach_target_role_heatmap_and_player_context():
    result = evaluate(
        config(),
        fatigue="Normal",
        fatigue_estimate=2.5,
        model_version="personal-v1",
        movement_features={
            "mean_speed_mps": 5,
            "history_distance_m": 650,
            "history_observed_s": 200,
        },
    )
    goal = result["goal_evaluations"][0]
    advice = result["recommendations"][0]
    assert result["trained_tactical_model"] is False
    assert goal["status"] == "below_position_target"
    assert goal["possibly_in_target_percent"] == 0
    assert goal["target_occupancy_percent"] == 60
    assert goal["directional_deviation_seconds"]["y"]["above_seconds"] == 30
    assert "Right winger" in advice["instruction"]
    assert "lateral lane" in advice["instruction"]
    assert "y=0–15 m" in advice["instruction"]
    assert advice["coach_instruction"] == "Stay in the assigned wide lane."
    assert "0.0%" in advice["basis"]
    assert sum(map(sum, result["heatmap_seconds"])) == 30
    assert result["player_context"]["estimated_current_fatigue_0_10"] == 2.5
    assert result["player_context"]["recent_mean_speed_kmh"] == 18
    assert result["player_context"]["observed_session_distance_m"] == 650


@pytest.mark.parametrize(
    "direction,x,phrase",
    [
        ("increasing_x", 10, "higher starting position"),
        ("decreasing_x", 100, "higher starting position"),
        ("increasing_x", 100, "assigned deeper position"),
        ("decreasing_x", 10, "assigned deeper position"),
    ],
)
def test_depth_advice_respects_attack_direction(direction, x, phrase):
    settings = config("hold_depth")
    settings.assignment.attack_direction = direction
    result = evaluate(settings, points(x=x, y=50))
    assert phrase in result["recommendations"][0]["instruction"]
    assert result["goal_evaluations"][0]["axes_evaluated"] == ["x"]


def test_boundary_uncertainty_cannot_be_called_a_positioning_failure():
    result = evaluate(config(), points(y=15, accuracy=3))
    goal = result["goal_evaluations"][0]
    assert goal["definitely_in_target_percent"] == 0
    assert goal["possibly_in_target_percent"] == 100
    assert goal["status"] == "boundary_uncertainty"
    assert result["recommendations"] == []


def test_goal_specific_zone_is_used_instead_of_default_assignment_zone():
    settings = config(
        target_zone={"x_min_m": 10, "x_max_m": 90, "y_min_m": 25, "y_max_m": 45}
    )
    result = evaluate(settings)
    assert result["goal_evaluations"][0]["status"] == "observed_target_met"
    assert result["recommendations"] == []


def test_position_metrics_are_time_weighted_not_packet_weighted():
    samples = points()
    original = evaluate(config(), samples)
    samples.insert(1, samples[0].model_copy(update={"timestamp_s": 0.5}))
    assert evaluate(config(), samples) == original


def test_unknown_phase_is_never_inferred_from_a_heatmap():
    result = evaluate(
        config(phase="in_possession"), feedback=Feedback(play_phase="in_possession")
    )
    assert result["goal_evaluations"][0]["status"] == "phase_data_required"
    assert not result["recommendations"]


def test_phase_specific_history_is_not_relabelled_by_current_feedback():
    samples = points(duration=60)
    phases = {
        p.timestamp_s: "in_possession" if p.timestamp_s <= 30 else "out_of_possession"
        for p in samples
    }
    result = evaluate(
        config(phase="in_possession"),
        samples,
        feedback=Feedback(play_phase="out_of_possession"),
        phases=phases,
    )
    goal = result["goal_evaluations"][0]
    assert goal["eligible_seconds"] == 30
    assert goal["status"] == "below_position_target"
    assert not goal["actionable_in_current_phase"]
    assert not result["recommendations"]
    assert sum(map(sum, goal["heatmap_seconds"])) == 30


@pytest.mark.parametrize("kind", ["forward_runs", "recovery_runs"])
@pytest.mark.parametrize("direction", ["increasing_x", "decreasing_x"])
def test_a_continuous_run_counts_once_in_each_attack_direction(kind, direction):
    settings = config(kind, minimum_runs_per_minute=1)
    settings.assignment.attack_direction = direction
    sign = (1 if direction == "increasing_x" else -1) * (
        1 if kind == "forward_runs" else -1
    )
    samples = points()
    for point in samples:
        point.x_m = (
            10 + 2 * point.timestamp_s if sign == 1 else 95 - 2 * point.timestamp_s
        )
    result = evaluate(settings, samples)
    goal = result["goal_evaluations"][0]
    assert goal["detected_runs"] == 1
    assert goal["detected_runs_per_minute"] == 2
    assert goal["status"] == "observed_target_met"
    assert not result["recommendations"]


def test_missing_runs_prompt_conditional_coach_review_not_fake_passing_context():
    result = evaluate(config("forward_runs", minimum_runs_per_minute=1))
    advice = result["recommendations"][0]
    assert advice["evidence"]["detected_runs"] == 0
    assert advice["requires_coach_context"]
    assert "After checking how the player feels" in advice["instruction"]
    assert "ball, teammates" in advice["instruction"]
    assert "below the coach target" in advice["basis"]


def test_gps_jitter_and_teleports_are_not_forward_runs():
    samples = points()
    for p in samples:
        p.x_m = 50 + (1 if p.timestamp_s % 2 else -1)
    result = evaluate(config("forward_runs", minimum_runs_per_minute=1), samples)
    assert result["goal_evaluations"][0]["detected_runs"] == 0
    teleports = points()
    for p in teleports:
        p.x_m = 10 if p.timestamp_s % 2 else 100
    result = evaluate(config("forward_runs", minimum_runs_per_minute=1), teleports)
    assert result["goal_evaluations"][0]["status"] == "insufficient_position_data"
    assert result["recommendations"] == []
    assert not positioning(teleports, Assignment(), Policy())["sufficient_quality"]


def test_separate_runs_are_counted_and_partial_runs_cannot_bridge_missing_gps():
    samples = points(duration=40)
    for p in samples:
        t = p.timestamp_s
        if t <= 10:
            p.x_m = 20 + 2 * t
        elif t <= 20:
            p.x_m, p.speed_kmh = 40, 0
        elif t <= 30:
            p.x_m = 40 + 2 * (t - 20)
        else:
            p.x_m, p.speed_kmh = 60, 0
    goal = evaluate(config("forward_runs", minimum_runs_per_minute=1), samples)[
        "goal_evaluations"
    ][0]
    assert goal["detected_runs"] == 2
    assert goal["detected_runs_per_minute"] == 3
    broken = points()
    for p in broken:
        t = p.timestamp_s
        if t <= 3:
            p.x_m = 20 + 2 * t
        elif t == 4:
            p.x_m, p.gps_accuracy_m = 100, None
        elif t <= 8:
            p.x_m = 40 + 2 * (t - 5)
        else:
            p.x_m, p.speed_kmh = 46, 0
    goal = evaluate(
        config(
            "forward_runs", minimum_runs_per_minute=1, minimum_observation_seconds=10
        ),
        broken,
    )["goal_evaluations"][0]
    assert goal["detected_runs"] == 0
    assert goal["status"] == "recorded_runs_below_target"


@pytest.mark.parametrize(
    "samples", [points(accuracy=None), points(accuracy=50), points(duration=9)]
)
def test_unreliable_or_short_observation_does_not_judge_execution(samples):
    result = evaluate(config(), samples)
    assert result["goal_evaluations"][0]["status"] == "insufficient_position_data"
    assert not result["recommendations"]


def test_unobserved_gap_counts_against_spatial_coverage():
    samples = points(duration=15) + [
        p.model_copy(update={"timestamp_s": p.timestamp_s + 100})
        for p in points(duration=15)
    ]
    result = evaluate(config(), samples)
    goal = result["goal_evaluations"][0]
    assert goal["eligible_seconds"] == 30
    assert goal["position_coverage_percent"] < 30
    assert goal["status"] == "insufficient_position_data"
    assert not result["recommendations"]


@pytest.mark.parametrize(
    "feedback,kwargs,status",
    [
        (Feedback(unresponsive=True), {}, "player_assessment_first"),
        (Feedback(pain_or_dizziness=True), {}, "player_assessment_first"),
        (Feedback(rpe_0_10=9), {}, "load_review_first"),
        (Feedback(), {"fatigue": "High"}, "load_review_first"),
        (Feedback(), {"persistent_high": True}, "load_review_first"),
        (Feedback(), {"fatigue": "High", "demo_only": True}, "simulation_only"),
    ],
)
def test_player_condition_takes_priority_over_more_running(feedback, kwargs, status):
    result = evaluate(
        config("forward_runs", minimum_runs_per_minute=3), feedback=feedback, **kwargs
    )
    assert result["status"] == status
    assert not any(
        r["code"] == "coach_goal_forward_runs" for r in result["recommendations"]
    )


def test_invalid_and_contradictory_coach_targets_are_rejected():
    with pytest.raises(ValidationError, match="coach-selected"):
        CoachInstruction(
            instruction_id="run", instruction="Run forward.", objective="forward_runs"
        )
    with pytest.raises(ValidationError, match="unique"):
        base = config().assignment.model_dump()
        base["instructions"] *= 2
        Assignment(**base)
    with pytest.raises(ValidationError, match="inside the pitch"):
        config(
            target_zone={"x_min_m": 10, "x_max_m": 200, "y_min_m": 10, "y_max_m": 20}
        )
    base = config().model_dump()
    goal = dict(base["assignment"]["instructions"][0])
    goal.update(
        instruction_id="opposite",
        target_zone={"x_min_m": 40, "x_max_m": 80, "y_min_m": 50, "y_max_m": 65},
    )
    base["assignment"]["instructions"].append(goal)
    with pytest.raises(ValidationError, match="incompatible occupancy"):
        Settings(**base)
    # Distinct phases can legitimately have different positioning targets.
    base["assignment"]["instructions"][0]["phase"] = "in_possession"
    base["assignment"]["instructions"][1]["phase"] = "out_of_possession"
    Settings(**base)
    base["assignment"]["instructions"][0]["phase"] = "any"
    Settings(**base)  # Different time denominators are not automatically contradictory.


def test_ai_api_returns_advice_persists_instructions_and_resets_phase_history(tmp_path):
    settings_path = tmp_path / "settings.json"
    settings = config(phase="in_possession")
    app = create_app(tmp_path / "missing.joblib", settings_path=settings_path)
    with TestClient(app) as client:
        client.put("/settings", json=settings.model_dump()).raise_for_status()
        client.post("/session/start", json={"session_id": "s"}).raise_for_status()
        request = {
            "player_id": "7",
            "session_id": "s",
            "source": "sensor",
            "samples": [p.model_dump() for p in points()],
            "feedback": {"play_phase": "in_possession"},
        }
        response = client.post("/analyze", json=request)
        response.raise_for_status()
        body = response.json()
        assert body["tactical_advice"]["goal_evaluations"][0]["eligible_seconds"] == 30
        codes = [a["code"] for a in body["suggestions"]]
        assert "coach_goal_maintain_width" in codes
        assert "return_to_zone" not in codes
        assert "maintain_assignment" not in codes
        request["samples"] = [
            p.model_copy(
                update={
                    "timestamp_s": p.timestamp_s + 31,
                    "total_distance_km": p.total_distance_km + 0.155,
                }
            ).model_dump()
            for p in points()
        ]
        request["feedback"]["play_phase"] = "out_of_possession"
        body = client.post("/analyze", json=request).json()
        goal = body["tactical_advice"]["goal_evaluations"][0]
        assert goal["eligible_seconds"] == 30  # Old phase tags were preserved.
        assert not goal["actionable_in_current_phase"]
        assert "coach_goal_maintain_width" not in [
            r["code"] for r in body["suggestions"]
        ]
        client.post("/session/start", json={"session_id": "new"}).raise_for_status()
        assert app.state.position_phases == {}
    with TestClient(
        create_app(tmp_path / "missing.joblib", settings_path=settings_path)
    ) as client:
        saved = client.get("/settings").json()
        assert (
            saved["assignment"]["instructions"][0]["instruction"]
            == "Stay in the assigned wide lane."
        )
