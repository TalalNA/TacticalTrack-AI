"""Coach-configured tactical decision support grounded in single-player data.

These are inspectable numerical rules, not a trained tactical-success model.
Free-text instructions are retained as the coach's wording; explicit objectives
define what can be measured. No ball/teammate/opponent state is inferred.
"""

from tacticaltrack.coaching import position_intervals, positioning, suggest


def coaching_analysis(
    settings,
    samples,
    feedback,
    *,
    fatigue=None,
    persistent_high=False,
    demo_only=False,
    **context,
):
    """One advice path for live inference and read-only test inspection.

    Preserve symptom/load priority and merge only currently actionable tactical
    recommendations. Test callers mark their enclosing response as simulation.
    """
    spatial = positioning(samples, settings.assignment, settings.policy)
    tactics = tactical_advice(
        settings,
        samples,
        feedback,
        fatigue=fatigue,
        persistent_high=persistent_high,
        demo_only=demo_only,
        **context,
    )
    recommendations = suggest(
        settings, feedback, spatial, fatigue, persistent_high, demo_only
    )
    if tactics["status"] == "evaluated":
        recommendations.extend(tactics["recommendations"])
    return {
        "positioning": spatial,
        "tactical_advice": tactics,
        "suggestions": recommendations,
    }


def _eligible(previous, point, phase, phases):
    return phase == "any" or (
        phases.get(previous.timestamp_s) == phase
        and phases.get(point.timestamp_s) == phase
    )


def _heatmap(intervals, assignment):
    bins = [[0.0] * 12 for _ in range(8)]
    for _, point, dt in intervals:
        row = min(7, int(point.y_m / assignment.pitch_width_m * 8))
        column = min(11, int(point.x_m / assignment.pitch_length_m * 12))
        bins[row][column] += dt
    return bins


def _zone_metrics(intervals, zone, objective):
    axes = (
        ["y"]
        if objective == "maintain_width"
        else ["x"]
        if objective == "hold_depth"
        else ["x", "y"]
    )
    inside = uncertain = outside = 0.0
    deviations = {axis: {"below_seconds": 0.0, "above_seconds": 0.0} for axis in axes}
    total = sum(dt for _, _, dt in intervals)
    mean_x = mean_y = 0.0
    for _, point, dt in intervals:
        definite_inside = possible_inside = True
        for axis in axes:
            value = getattr(point, f"{axis}_m")
            lower, upper = (
                getattr(zone, f"{axis}_min_m"),
                getattr(zone, f"{axis}_max_m"),
            )
            accuracy = point.gps_accuracy_m
            definite_inside &= lower + accuracy <= value <= upper - accuracy
            possible_inside &= lower - accuracy <= value <= upper + accuracy
            if value + accuracy < lower:
                deviations[axis]["below_seconds"] += dt
            elif value - accuracy > upper:
                deviations[axis]["above_seconds"] += dt
        if definite_inside:
            inside += dt
        elif possible_inside:
            uncertain += dt
        else:
            outside += dt
        mean_x += point.x_m * dt
        mean_y += point.y_m * dt
    return {
        "axes_evaluated": axes,
        "definitely_in_target_percent": inside / total * 100,
        "possibly_in_target_percent": (inside + uncertain) / total * 100,
        "boundary_uncertain_percent": uncertain / total * 100,
        "definitely_outside_target_percent": outside / total * 100,
        "average_position_m": {"x": mean_x / total, "y": mean_y / total},
        "directional_deviation_seconds": deviations,
    }


def _run_count(intervals, direction, instruction):
    count = 0
    start = last = None
    counted = False
    for previous, point, _ in intervals:
        fast = (
            min(previous.speed_kmh, point.speed_kmh)
            >= instruction.minimum_run_speed_kmh
        )
        progressing = direction * (point.x_m - previous.x_m) >= 0
        if not fast or not progressing:
            start = last = None
            counted = False
            continue
        if last != previous.timestamp_s:
            start = previous
            counted = False
        last = point.timestamp_s
        progress_lower_bound = (
            direction * (point.x_m - start.x_m)
            - start.gps_accuracy_m
            - point.gps_accuracy_m
        )
        if not counted and progress_lower_bound >= instruction.minimum_run_progress_m:
            count += 1
            counted = True
    return count


def _position_cue(evaluation, assignment):
    deviations = evaluation["directional_deviation_seconds"]
    choices = [
        (seconds, axis, side)
        for axis, sides in deviations.items()
        for side, seconds in sides.items()
        if seconds > 0
    ]
    if not choices:
        return "restore the coach-assigned positioning"
    _, axis, side = max(choices)
    if axis == "y":
        return "restore the coach-assigned lateral lane"
    deeper = (side == "below_seconds") == (
        assignment.attack_direction == "increasing_x"
    )
    return (
        "take up a higher starting position"
        if deeper
        else "recover to the assigned deeper position"
    )


def tactical_advice(
    settings,
    samples,
    feedback,
    *,
    phases=None,
    fatigue=None,
    fatigue_estimate=None,
    model_version=None,
    persistent_high=False,
    demo_only=False,
    movement_features=None,
):
    """Evaluate explicit coach objectives over the accepted spatial window.

    `phases` maps sample timestamps to the phase actually reported at ingestion.
    The current phase never relabels older positions. Phase-specific findings
    can be reviewed retrospectively; actionable advice waits for that phase.
    """
    assignment, policy = settings.assignment, settings.policy
    phases = phases or {}
    intervals = list(position_intervals(samples, assignment, policy))
    observed = (
        samples[-1].timestamp_s - samples[0].timestamp_s if len(samples) > 1 else 0.0
    )
    reliable = sum(dt for _, _, dt in intervals)
    features = movement_features or {}
    result = {
        "player_id": settings.player.player_id,
        "role": assignment.role,
        "method": "coach_configured_numerical_rules",
        "trained_tactical_model": False,
        "play_phase": feedback.play_phase,
        "window_start_s": samples[0].timestamp_s if samples else None,
        "window_end_s": samples[-1].timestamp_s if samples else None,
        "window_seconds": observed,
        "reliable_position_seconds": reliable,
        "position_coverage_percent": reliable / observed * 100 if observed else 0.0,
        "heatmap_seconds": _heatmap(intervals, assignment),
        "player_context": {
            "estimated_current_fatigue_0_10": fatigue_estimate
            if not demo_only
            else None,
            "fatigue_model_version": model_version if not demo_only else None,
            "reported_exertion_0_10": feedback.rpe_0_10,
            "recent_mean_speed_kmh": features.get("mean_speed_mps") * 3.6
            if features.get("mean_speed_mps") is not None
            else None,
            "observed_session_distance_m": features.get("history_distance_m"),
            "observed_session_seconds": features.get("history_observed_s"),
        },
        "goal_evaluations": [],
        "recommendations": [],
        "limitations": [
            "Single-player position cannot establish passing options, possession, marking, or tactical success.",
            "Targets are selected by the coach, not universal positional standards.",
            "Coach text is preserved; structured objectives determine the numerical assessment.",
        ],
    }
    if feedback.unresponsive or feedback.pain_or_dizziness:
        return {**result, "status": "player_assessment_first"}
    high_report = feedback.rpe_0_10 is not None and feedback.rpe_0_10 >= policy.high_rpe
    if high_report or (not demo_only and (fatigue == "High" or persistent_high)):
        result["recommendations"].append(
            {
                "code": "review_assignment_load",
                "priority": "high",
                "instruction": f"Review the workload assigned to the {assignment.role} with the player before requesting additional runs; follow the existing load/recovery advice.",
                "basis": "Current reported exertion or a measured fatigue concern takes priority over tactical workload targets.",
                "evidence": {
                    "high_reported_exertion": high_report,
                    "high_estimated_fatigue": not demo_only and fatigue == "High",
                    "persistent_high": not demo_only and persistent_high,
                },
                "requires_coach_context": True,
            }
        )
        return {**result, "status": "load_review_first"}
    if demo_only:
        return {**result, "status": "simulation_only"}
    if not assignment.instructions:
        return {**result, "status": "coach_instructions_required"}

    for instruction in assignment.instructions:
        eligible = [
            (a, b, dt)
            for a, b, dt in intervals
            if _eligible(a, b, instruction.phase, phases)
        ]
        # Include gaps/poor GPS in the potential duration: filtering bad fixes
        # must not turn a small good fragment into apparent full coverage.
        phase_duration = (
            observed
            if instruction.phase == "any"
            else sum(
                b.timestamp_s - a.timestamp_s
                for a, b in zip(samples, samples[1:])
                if b.timestamp_s > a.timestamp_s
                and _eligible(a, b, instruction.phase, phases)
            )
        )
        seconds = sum(dt for _, _, dt in eligible)
        coverage = seconds / phase_duration * 100 if phase_duration else 0.0
        evaluation = {
            "instruction_id": instruction.instruction_id,
            "coach_instruction": instruction.instruction,
            "objective": instruction.objective,
            "phase": instruction.phase,
            "eligible_seconds": seconds,
            "position_coverage_percent": coverage,
            "minimum_observation_seconds": instruction.minimum_observation_seconds,
            "actionable_in_current_phase": instruction.phase
            in {"any", feedback.play_phase},
        }
        if instruction.phase != "any" and not phase_duration:
            result["goal_evaluations"].append(
                {**evaluation, "status": "phase_data_required"}
            )
            continue
        if seconds < instruction.minimum_observation_seconds or coverage < 80:
            result["goal_evaluations"].append(
                {**evaluation, "status": "insufficient_position_data"}
            )
            continue
        evaluation["heatmap_seconds"] = _heatmap(eligible, assignment)
        running = instruction.objective in {"forward_runs", "recovery_runs"}
        if running:
            attack = 1 if assignment.attack_direction == "increasing_x" else -1
            direction = attack if instruction.objective == "forward_runs" else -attack
            count = _run_count(eligible, direction, instruction)
            rate = count / seconds * 60
            evaluation.update(
                detected_runs=count,
                detected_runs_per_minute=rate,
                target_runs_per_minute=instruction.minimum_runs_per_minute,
                minimum_run_progress_m=instruction.minimum_run_progress_m,
                minimum_run_speed_kmh=instruction.minimum_run_speed_kmh,
                run_direction="increasing_x" if direction == 1 else "decreasing_x",
                status="observed_target_met"
                if rate >= instruction.minimum_runs_per_minute
                else "recorded_runs_below_target",
            )
        else:
            zone = instruction.target_zone or assignment
            evaluation.update(_zone_metrics(eligible, zone, instruction.objective))
            target = instruction.target_occupancy_percent
            if target is None:
                target = policy.target_occupancy_percent
            lower = evaluation["definitely_in_target_percent"]
            upper = evaluation["possibly_in_target_percent"]
            evaluation.update(
                target_occupancy_percent=target,
                target_zone={
                    name: getattr(zone, name)
                    for name in ["x_min_m", "x_max_m", "y_min_m", "y_max_m"]
                },
                status="observed_target_met"
                if lower >= target
                else "below_position_target"
                if upper < target
                else "boundary_uncertainty",
            )
        result["goal_evaluations"].append(evaluation)
        if not evaluation["actionable_in_current_phase"]:
            continue
        if evaluation["status"] == "below_position_target":
            bounds = evaluation["target_zone"]
            axes = evaluation["axes_evaluated"]
            target_text = ", ".join(
                f"{axis}={bounds[f'{axis}_min_m']:g}–{bounds[f'{axis}_max_m']:g} m"
                for axis in axes
            )
            cue = _position_cue(evaluation, assignment)
            instruction_text = (
                f"Ask the {assignment.role} to {cue} ({target_text}) "
                "when the current play permits. Use the next pause to clarify the role and the intended movement."
            )
            basis = (
                f"{seconds:g} reliable seconds in phase {instruction.phase}: even allowing for GPS uncertainty, "
                f"at most {evaluation['possibly_in_target_percent']:.1f}% was in the target; "
                f"the coach requested {evaluation['target_occupancy_percent']:g}%."
            )
        elif evaluation["status"] == "recorded_runs_below_target":
            run_type = (
                "forward" if instruction.objective == "forward_runs" else "recovery"
            )
            instruction_text = (
                f"After checking how the player feels, review the {assignment.role}'s {run_type} runs "
                f"against the coach target of {instruction.minimum_runs_per_minute:g}/minute. "
                "Coordinate the next effort with the ball, teammates and available space; a low recorded count alone does not prove poor execution."
            )
            basis = (
                f"{evaluation['detected_runs']} longitudinal runs recorded in {seconds:g} reliable seconds "
                f"({evaluation['detected_runs_per_minute']:.2f}/minute), below the coach target "
                f"{instruction.minimum_runs_per_minute:g}/minute. Runs require at least "
                f"{instruction.minimum_run_progress_m:g} m progress after GPS uncertainty and "
                f"{instruction.minimum_run_speed_kmh:g} km/h."
            )
        else:
            continue
        result["recommendations"].append(
            {
                "code": f"coach_goal_{instruction.objective}",
                "priority": "medium",
                "instruction_id": instruction.instruction_id,
                "coach_instruction": instruction.instruction,
                "instruction": instruction_text,
                "basis": basis,
                "evidence": evaluation,
                "requires_coach_context": True,
            }
        )
    if fatigue_estimate is None:
        result["limitations"].append(
            "Current fatigue is unavailable; run advice requires a direct player check."
        )
    return {**result, "status": "evaluated"}
