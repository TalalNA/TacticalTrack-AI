"""Explicit coaching rules; these are not an injury prediction model."""

from math import hypot
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tacticaltrack.features import Measurement


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, str_strip_whitespace=True
    )


class PlayerProfile(StrictModel):
    player_id: str = Field(min_length=1, max_length=64)
    height_cm: float = Field(ge=100, le=250)
    weight_kg: float = Field(ge=25, le=250)


PlayPhase = Literal[
    "unknown",
    "in_possession",
    "out_of_possession",
    "attacking_transition",
    "defensive_transition",
]


class TargetZone(StrictModel):
    x_min_m: float = Field(ge=0)
    x_max_m: float = Field(gt=0)
    y_min_m: float = Field(ge=0)
    y_max_m: float = Field(gt=0)

    @model_validator(mode="after")
    def ordered(self):
        if self.x_min_m >= self.x_max_m or self.y_min_m >= self.y_max_m:
            raise ValueError("A tactical target zone needs increasing x and y bounds.")
        return self


class CoachInstruction(StrictModel):
    instruction_id: str = Field(min_length=1, max_length=64)
    instruction: str = Field(min_length=1, max_length=500)
    objective: Literal[
        "occupy_zone", "maintain_width", "hold_depth", "forward_runs", "recovery_runs"
    ]
    phase: Literal[
        "any",
        "in_possession",
        "out_of_possession",
        "attacking_transition",
        "defensive_transition",
    ] = "any"
    target_zone: TargetZone | None = None
    target_occupancy_percent: float | None = Field(default=None, ge=0, le=100)
    minimum_runs_per_minute: float | None = Field(default=None, gt=0, le=10)
    minimum_run_progress_m: float = Field(default=8, ge=3, le=50)
    minimum_run_speed_kmh: float = Field(default=12, ge=1, le=40)
    minimum_observation_seconds: float = Field(default=30, ge=10, le=300)

    @model_validator(mode="after")
    def objective_targets(self):
        running = self.objective in {"forward_runs", "recovery_runs"}
        if running and self.minimum_runs_per_minute is None:
            raise ValueError(
                "Run objectives require a coach-selected minimum_runs_per_minute."
            )
        if running and (
            self.target_zone is not None or self.target_occupancy_percent is not None
        ):
            raise ValueError(
                "Run objectives use movement targets, not zone occupancy targets."
            )
        if not running and self.minimum_runs_per_minute is not None:
            raise ValueError("Position objectives do not use a run-rate target.")
        return self


class Assignment(StrictModel):
    pitch_length_m: float = Field(default=105, ge=20, le=120)
    pitch_width_m: float = Field(default=68, ge=10, le=90)
    x_min_m: float = Field(default=40, ge=0)
    x_max_m: float = Field(default=70, gt=0)
    y_min_m: float = Field(default=0, ge=0)
    y_max_m: float = Field(default=25, gt=0)
    attack_direction: Literal["increasing_x", "decreasing_x"] = "increasing_x"
    role: str = Field(default="Wide midfielder", min_length=1, max_length=80)
    instructions: list[CoachInstruction] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def valid_zone(self):
        if not 0 <= self.x_min_m < self.x_max_m <= self.pitch_length_m:
            raise ValueError("Target x zone must fit inside the pitch length.")
        if not 0 <= self.y_min_m < self.y_max_m <= self.pitch_width_m:
            raise ValueError("Target y zone must fit inside the pitch width.")
        if len({i.instruction_id for i in self.instructions}) != len(self.instructions):
            raise ValueError("Coach instruction IDs must be unique.")
        for instruction in self.instructions:
            zone = instruction.target_zone
            if zone and (
                zone.x_max_m > self.pitch_length_m or zone.y_max_m > self.pitch_width_m
            ):
                raise ValueError(
                    "Every instruction target zone must fit inside the pitch."
                )
        return self


class Policy(StrictModel):
    high_rpe: float = Field(default=8, ge=1, le=10)
    persistent_high_seconds: float = Field(default=120, ge=30, le=600)
    recovery_minutes: float = Field(default=3, ge=1, le=30)
    target_occupancy_percent: float = Field(default=60, ge=0, le=100)
    max_gps_accuracy_m: float = Field(default=5, ge=1, le=20)


def _check_joint_occupancy(instructions, assignment, policy):
    """Check simultaneous occupancy constraints, including groups of 3+ goals.

    Each cell/boundary of the target rectangles has a fixed membership pattern.
    A feasible distribution of time across those patterns must meet every goal.
    Pairwise checks alone miss, for example, three disjoint lanes at 40% each.
    Phases have separate denominators and are deliberately solved separately.
    """
    from scipy.optimize import linprog

    for phase in {i.phase for i in instructions}:
        goals = [i for i in instructions if i.phase == phase]
        if len(goals) < 3:
            continue
        zones = [i.target_zone or assignment for i in goals]
        axes = [
            ["y"]
            if i.objective == "maintain_width"
            else ["x"]
            if i.objective == "hold_depth"
            else ["x", "y"]
            for i in goals
        ]
        coordinates = {}
        for axis, dimension in [
            ("x", assignment.pitch_length_m),
            ("y", assignment.pitch_width_m),
        ]:
            edges = sorted(
                {
                    0.0,
                    dimension,
                    *[
                        getattr(z, f"{axis}_{bound}_m")
                        for z, evaluated in zip(zones, axes)
                        if axis in evaluated
                        for bound in ["min", "max"]
                    ],
                }
            )
            coordinates[axis] = edges + [(a + b) / 2 for a, b in zip(edges, edges[1:])]
        patterns = sorted(
            {
                tuple(
                    int(
                        all(
                            getattr(z, f"{axis}_min_m")
                            <= point[axis]
                            <= getattr(z, f"{axis}_max_m")
                            for axis in evaluated
                        )
                    )
                    for z, evaluated in zip(zones, axes)
                )
                for x in coordinates["x"]
                for y in coordinates["y"]
                for point in [{"x": x, "y": y}]
            }
        )
        targets = [
            i.target_occupancy_percent
            if i.target_occupancy_percent is not None
            else policy.target_occupancy_percent
            for i in goals
        ]
        feasibility = linprog(
            [0.0] * len(patterns),
            A_ub=[[-pattern[j] for pattern in patterns] for j in range(len(goals))],
            b_ub=[-target / 100 for target in targets],
            A_eq=[[1.0] * len(patterns)],
            b_eq=[1.0],
            bounds=(0, 1),
            method="highs",
        )
        if feasibility.status == 2:
            raise ValueError(
                "Coach instructions demand incompatible occupancy in the same phase."
            )
        if not feasibility.success:
            raise ValueError("Coach target feasibility could not be verified.")


class Settings(StrictModel):
    player: PlayerProfile
    assignment: Assignment = Field(default_factory=Assignment)
    policy: Policy = Field(default_factory=Policy)

    @model_validator(mode="after")
    def compatible_coach_targets(self):
        positional = [
            i
            for i in self.assignment.instructions
            if i.objective in {"occupy_zone", "maintain_width", "hold_depth"}
        ]
        for index, left in enumerate(positional):
            for right in positional[index + 1 :]:
                # Different phase scopes have different time denominators.
                # An all-play target and a possession-only target may coexist.
                if left.phase != right.phase:
                    continue
                left_zone, right_zone = (
                    left.target_zone or self.assignment,
                    right.target_zone or self.assignment,
                )
                left_axes = (
                    {"y"}
                    if left.objective == "maintain_width"
                    else {"x"}
                    if left.objective == "hold_depth"
                    else {"x", "y"}
                )
                right_axes = (
                    {"y"}
                    if right.objective == "maintain_width"
                    else {"x"}
                    if right.objective == "hold_depth"
                    else {"x", "y"}
                )
                disjoint = any(
                    getattr(left_zone, f"{a}_max_m") < getattr(right_zone, f"{a}_min_m")
                    or getattr(right_zone, f"{a}_max_m")
                    < getattr(left_zone, f"{a}_min_m")
                    for a in left_axes & right_axes
                )
                targets = [
                    (
                        i.target_occupancy_percent
                        if i.target_occupancy_percent is not None
                        else self.policy.target_occupancy_percent
                    )
                    for i in [left, right]
                ]
                if disjoint and sum(targets) > 100:
                    raise ValueError(
                        "Coach instructions demand incompatible occupancy in the same phase."
                    )
        if len(positional) >= 3:
            _check_joint_occupancy(positional, self.assignment, self.policy)
        return self


class Feedback(StrictModel):
    play_phase: PlayPhase = "unknown"
    rpe_0_10: float | None = Field(default=None, ge=0, le=10)
    response_to_instructions: Literal["unknown", "normal", "poor"] = "unknown"
    recovery_minutes: float = Field(default=0, ge=0, le=120)
    recovery_trend: Literal["unknown", "improving", "not_improving"] = "unknown"
    pain_or_dizziness: bool = False
    unresponsive: bool = False
    forward_lane: Literal["unknown", "clear", "blocked"] = "unknown"


class TrackSample(StrictModel):
    timestamp_s: float = Field(ge=0)
    speed_kmh: float = Field(ge=0, le=54)
    total_distance_km: float = Field(ge=0)
    linear_acceleration_mps2: float = Field(ge=-50, le=50)
    x_m: float = Field(ge=0)
    y_m: float = Field(ge=0)
    gps_accuracy_m: float | None = Field(default=None, gt=0, le=1000)

    def measurement(self) -> Measurement:
        return Measurement(
            timestamp_s=self.timestamp_s,
            speed_mps=self.speed_kmh / 3.6,
            total_distance_m=self.total_distance_km * 1000,
            linear_acceleration_mps2=self.linear_acceleration_mps2,
        )


def position_intervals(
    samples: list[TrackSample], assignment: Assignment, policy: Policy
):
    """Reliable synchronized intervals; gaps and impossible GPS jumps are not movement."""
    for previous, point in zip(samples, samples[1:]):
        dt = point.timestamp_s - previous.timestamp_s
        if not 0 < dt <= 2:
            continue
        accuracies = [previous.gps_accuracy_m, point.gps_accuracy_m]
        if any(a is None or a > policy.max_gps_accuracy_m for a in accuracies):
            continue
        if any(
            p.x_m > assignment.pitch_length_m or p.y_m > assignment.pitch_width_m
            for p in [previous, point]
        ):
            continue
        # Human-speed ceiling plus both endpoint uncertainty radii. Reject a
        # teleport even when the receiver claims good accuracy.
        if hypot(point.x_m - previous.x_m, point.y_m - previous.y_m) > 15 * dt + sum(
            accuracies
        ):
            continue
        yield previous, point, dt


def positioning(
    samples: list[TrackSample], assignment: Assignment, policy: Policy
) -> dict:
    """Time-weighted spatial bins, ignoring gaps and uncertain locations."""
    heatmap = [[0.0 for _ in range(12)] for _ in range(8)]
    inside = uncertain = valid = 0.0
    observed = (
        samples[-1].timestamp_s - samples[0].timestamp_s if len(samples) > 1 else 0.0
    )
    for previous, point, dt in position_intervals(samples, assignment, policy):
        accuracy = point.gps_accuracy_m
        valid += dt
        col = min(11, int(point.x_m / assignment.pitch_length_m * 12))
        row = min(7, int(point.y_m / assignment.pitch_width_m * 8))
        heatmap[row][col] += dt
        if (
            assignment.x_min_m + accuracy <= point.x_m <= assignment.x_max_m - accuracy
            and assignment.y_min_m + accuracy
            <= point.y_m
            <= assignment.y_max_m - accuracy
        ):
            inside += dt
        elif (
            assignment.x_min_m - accuracy <= point.x_m <= assignment.x_max_m + accuracy
            and assignment.y_min_m - accuracy
            <= point.y_m
            <= assignment.y_max_m + accuracy
        ):
            uncertain += dt
    coverage = valid / observed * 100 if observed else 0
    return {
        "heatmap_seconds": heatmap,
        "window_seconds": samples[-1].timestamp_s - samples[0].timestamp_s
        if samples
        else 0,
        "valid_position_seconds": valid,
        "position_coverage_percent": round(coverage, 2),
        "definitely_in_zone_percent": round(inside / valid * 100, 2) if valid else None,
        "boundary_uncertain_percent": round(uncertain / valid * 100, 2)
        if valid
        else None,
        "sufficient_quality": valid >= 10 and coverage >= 80,
    }


def suggest(
    settings: Settings | None,
    feedback: Feedback,
    spatial: dict,
    fatigue: str | None,
    persistent_high: bool,
    demo_only: bool,
) -> list[dict]:
    actions = []

    def add(code, priority, instruction, basis):
        actions.append(
            {
                "code": code,
                "priority": priority,
                "instruction": instruction,
                "basis": basis,
            }
        )

    # Human-reported symptoms override tactical and demonstration predictions.
    if feedback.unresponsive:
        add(
            "emergency",
            "urgent",
            "Stop play. Seek emergency medical help now; follow dispatcher guidance and trained first-aid procedures.",
            "Manager reports actual unresponsiveness; do not wait for AI.",
        )
        return actions
    if feedback.pain_or_dizziness:
        add(
            "stop_and_assess",
            "urgent",
            "Remove the player from activity and arrange assessment by qualified medical staff before returning to play.",
            "Manager reports pain or dizziness, not a sensor diagnosis.",
        )
        return actions
    if settings is None:
        raise ValueError("A profile is required for non-emergency coaching.")
    high_report = (
        feedback.rpe_0_10 is not None and feedback.rpe_0_10 >= settings.policy.high_rpe
    )
    real_model_high = fatigue == "High" and not demo_only
    concern = high_report or real_model_high
    if (
        concern
        and feedback.response_to_instructions == "poor"
        and feedback.recovery_trend == "not_improving"
        and feedback.recovery_minutes >= settings.policy.recovery_minutes
    ):
        add(
            "consider_substitution",
            "high",
            "Bench/substitute the player and arrange a coach or medical review before further exertion.",
            "High exertion or non-demo fatigue estimate plus manager-reported poor response and no improvement after the configured recovery period. Prototype rule, not quantified injury risk.",
        )
        return actions
    if concern or (persistent_high and not demo_only):
        add(
            "reduce_load_and_check",
            "high",
            "Pause intense efforts, check how the player feels, reduce load and reassess. Consider substitution if the player is not recovering.",
            "High reported exertion or a non-demo movement-based concern; coach review is required.",
        )
        return actions
    if demo_only:
        add(
            "demo_only",
            "info",
            "Model fatigue is a simulation. Do not use it to make a real substitution decision; enter current player feedback.",
            "Synthetic model or simulated telemetry.",
        )
    elif fatigue is None:
        add(
            "fatigue_unavailable",
            "info",
            "No compatible model is loaded; fatigue is unavailable. Use direct observation and player feedback.",
            "No inference was made.",
        )
    if not spatial["sufficient_quality"]:
        add(
            "position_quality",
            "info",
            "Collect at least 10 seconds of reliable pitch positions before judging zone adherence.",
            "Position coverage, GPS accuracy or duration is insufficient.",
        )
        return actions
    # Only definite outside time, not uncertain boundary points, can trigger drift.
    possible_inside = (
        spatial["definitely_in_zone_percent"] + spatial["boundary_uncertain_percent"]
    )
    if (
        not settings.assignment.instructions
        and possible_inside < settings.policy.target_occupancy_percent
    ):
        add(
            "return_to_zone",
            "medium",
            f"Ask the {settings.assignment.role} to recover toward the assigned zone during the selected drill phase; review whether the assignment fits the current situation.",
            "Time-weighted zone occupancy, allowing for GPS uncertainty; coach-configured target, not a universal football standard.",
        )
    if feedback.forward_lane == "blocked":
        add(
            "blocked_forward",
            "medium",
            "If support is available, play a safe sideways/backward pass and move to offer a return option. Consider a one-two or an overlap with a teammate only when space and defensive cover allow.",
            "Manager reports the forward lane is blocked. Conditional coaching options inspired by FIFA combination-play guidance; defenders and ball are not tracked.",
        )
    elif feedback.forward_lane == "unknown":
        add(
            "observe_context",
            "info",
            "Check the ball, teammates and defenders before asking for a forward run. A heatmap alone cannot explain why progression stopped.",
            "Single-player location cannot reveal passing lanes or tactical intent.",
        )
    if not settings.assignment.instructions and not any(
        a["code"] == "return_to_zone" for a in actions
    ):
        add(
            "maintain_assignment",
            "info",
            "Continue following the manager's assigned zone and review it when the phase of play changes.",
            "No definite zone deviation detected; this does not prove tactical correctness.",
        )
    return actions
