"""Local AI test helpers: read-only inspection and disposable fixture experiments.

No generated measurement or hypothetical answer is sent to the measured store.
The normal manual demonstration learner remains separate from these experiments.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import joblib
import numpy as np
from pydantic import Field, model_validator

from tacticaltrack.ai_store import AIStore, StoreConflict
from tacticaltrack.coaching import (
    Feedback,
    Settings,
    StrictModel,
    TrackSample,
)
from tacticaltrack.demonstration import ManualControls, example_scenarios, make_samples
from tacticaltrack.fatigue_models import algorithms
from tacticaltrack.features import extract_features
from tacticaltrack.hardware import fatigue_history_features, features_from_track
from tacticaltrack.personal_learning import PersonalLearner
from tacticaltrack.regression import (
    explain_report,
    predict_report,
    replay_public_evaluation,
)
from tacticaltrack.tactical_advice import coaching_analysis, tactical_advice


class PhaseSegment(StrictModel):
    start_timestamp_s: float = Field(ge=0)
    phase: Literal[
        "unknown",
        "in_possession",
        "out_of_possession",
        "attacking_transition",
        "defensive_transition",
    ]


class Inspection(StrictModel):
    settings: Settings
    samples: list[TrackSample] = Field(min_length=3, max_length=50000)
    feedback: Feedback = Field(default_factory=Feedback)
    phase_segments: list[PhaseSegment] = Field(default_factory=list, max_length=500)
    prediction_workspace: Literal["demonstration", "measured"] = "demonstration"
    fatigue_mode: Literal["unavailable", "active_model", "manual_simulation"] = (
        "unavailable"
    )
    simulated_fatigue_0_10: float | None = Field(default=None, ge=0, le=10)
    persistent_high: bool = False
    recording_starts_session: bool = False

    @model_validator(mode="after")
    def explicit_simulation(self):
        if (self.fatigue_mode == "manual_simulation") != (
            self.simulated_fatigue_0_10 is not None
        ):
            raise ValueError(
                "Only manual_simulation accepts a hypothetical fatigue score; that mode requires one."
            )
        times = [s.start_timestamp_s for s in self.phase_segments]
        if times != sorted(set(times)):
            raise ValueError("Phase segments need unique increasing start timestamps.")
        return self


def inspect(request, *, learner=None, public_artifact=None):
    samples, settings = request.samples, request.settings
    if any(
        p.x_m > settings.assignment.pitch_length_m
        or p.y_m > settings.assignment.pitch_width_m
        for p in samples
    ):
        raise ValueError("Positions must fit the configured pitch.")
    extract_features([p.measurement() for p in samples])
    features = {
        **features_from_track(samples, settings.player),
        **fatigue_history_features(samples),
    }
    prediction = None
    prediction_error = None
    artifact = None
    calculation = None
    if request.fatigue_mode == "manual_simulation":
        prediction = request.simulated_fatigue_0_10
    elif request.fatigue_mode == "active_model":
        artifact = (
            learner.active_artifact(settings.player.player_id) if learner else None
        )
        if artifact is None:
            prediction_error = (
                "No active model for this player in the selected workspace."
            )
        elif (
            artifact["metadata"].get("history_feature_version")
            and not request.recording_starts_session
        ):
            prediction_error = "This model needs session history. Supply a recording from session start and confirm that below the input controls."
        else:
            try:
                prediction = predict_report(artifact, features)
                calculation = explain_report(artifact, features)
            except ValueError as error:
                prediction_error = str(error)
    fatigue = (
        None
        if prediction is None
        else "Normal"
        if prediction <= 3
        else "Moderate"
        if prediction <= 6
        else "High"
    )
    # This is an explicit what-if experiment, never a real-player decision. Run
    # the production rule engine with hypothetical inputs, then mark the entire
    # response as simulation. It does not call /analyze or record measurements.
    recent = [p for p in samples if p.timestamp_s >= samples[-1].timestamp_s - 300]
    phases = {}
    index = 0
    phase = "unknown" if request.phase_segments else request.feedback.play_phase
    for point in recent:
        while (
            index < len(request.phase_segments)
            and request.phase_segments[index].start_timestamp_s <= point.timestamp_s
        ):
            phase = request.phase_segments[index].phase
            index += 1
        phases[point.timestamp_s] = phase
    metadata = artifact["metadata"] if artifact else {}
    coaching = coaching_analysis(
        settings,
        recent,
        request.feedback,
        phases=phases,
        fatigue=fatigue,
        fatigue_estimate=prediction,
        model_version=metadata.get("model_version"),
        persistent_high=request.persistent_high,
        movement_features=features,
    )
    # No requested estimate, no trained model and missing history are different
    # states. Do not report a missing model when the tester disabled prediction.
    for recommendation in coaching["suggestions"]:
        if recommendation["code"] != "fatigue_unavailable":
            continue
        if request.fatigue_mode == "unavailable":
            recommendation["instruction"] = (
                "Fatigue prediction is disabled for this inspection. Select Active model "
                "in selected data workspace to predict, or Manual hypothetical fatigue "
                "to test a coaching condition."
            )
            recommendation["basis"] = (
                "No fatigue estimate was requested. Positioning can still be evaluated."
            )
        elif prediction_error:
            recommendation["instruction"] = (
                f"Fatigue prediction unavailable: {prediction_error}"
            )
            recommendation["basis"] = (
                "The selected prediction could not be completed; no score was invented."
            )
    public = {
        "status": "unavailable",
        "reason": "No public whole-session model is loaded.",
    }
    if public_artifact is not None:
        if samples[-1].timestamp_s - samples[0].timestamp_s < 600:
            public = {
                "status": "needs_full_session",
                "reason": "Use at least 600 seconds of complete session measurements, not a 30-second window.",
            }
        elif not request.recording_starts_session:
            public = {
                "status": "needs_full_session",
                "reason": "Confirm the supplied recording starts at the beginning of the session.",
            }
        else:
            try:
                value = predict_report(
                    public_artifact,
                    features_from_track(samples, settings.player, window_seconds=None),
                )
                public = {
                    "status": "estimated",
                    "estimated_session_exertion_0_10": value,
                    "target": "completed_session_exertion_not_current_fatigue",
                }
            except ValueError as error:
                public = {"status": "unavailable_measurements", "reason": str(error)}
    return {
        "data_origin": "demonstration",
        "simulation_only": True,
        "saved": False,
        "description": "Read-only what-if inspection. Scores and advice here are test outputs, not real-player decisions.",
        "features": features,
        "history_scope": "provided_recording_from_session_start"
        if request.recording_starts_session
        else "provided_samples_only",
        "fatigue": {
            "prediction_0_10": prediction,
            "class": fatigue,
            "source": request.fatigue_mode,
            "error": prediction_error,
            "model_version": metadata.get("model_version"),
            "model_selection": metadata.get("model_selection"),
            "calculation": calculation,
        },
        **coaching,
        "public_session_model": public,
    }


def run_checks(public_artifact=None, public_data_path=None):
    """Fixed-size, disposable software experiment. Never trains a measured model."""
    checks = []
    details = {"available_algorithms": algorithms()}

    def check(name, passed, summary):
        checks.append(
            {
                "feature": name,
                "status": "passed" if passed else "failed",
                "summary": summary,
            }
        )

    with TemporaryDirectory(prefix="tacticaltrack-feature-test-") as folder:
        store = AIStore(
            f"sqlite:///{folder}/fixtures.sqlite3", data_origin="demonstration"
        )
        learner = PersonalLearner(
            store,
            Path(folder) / "models",
            public_artifact=public_artifact,
            experiment_mode=True,
        )
        player = {"player_id": "fixture-player", "height_cm": 180, "weight_kg": 75}
        scenarios = example_scenarios()
        profile = Settings(player=player).player
        # All repeated fixture sessions reuse these six immutable templates.
        # Recompute only the session timestamp offset, not identical features.
        templates = []
        for scenario in scenarios:
            parameters = {k: v for k, v in scenario.items() if k != "fatigue_0_10"}
            samples = make_samples(ManualControls(**parameters))
            features = {
                **features_from_track(samples, profile),
                **fatigue_history_features(samples),
            }
            templates.append((samples, features, scenario["fatigue_0_10"]))

        def session(identifier, player_id, mode="training"):
            for i, (samples, features, answer) in enumerate(templates):
                shifted = [
                    p.model_copy(update={"timestamp_s": p.timestamp_s + i * 40})
                    for p in samples
                ]
                store.record_window(
                    player_id=player_id,
                    session_id=identifier,
                    mode=mode,
                    profile={**player, "player_id": player_id},
                    timestamp_s=shifted[-1].timestamp_s,
                    features=features,
                    samples=[p.model_dump() for p in shifted],
                )
                if mode == "training":
                    store.label_window(
                        player_id,
                        identifier,
                        shifted[-1].timestamp_s,
                        answer,
                    )
            store.complete_session(player_id, identifier)

        try:
            cold = learner.train_player(player["player_id"])
            check(
                "Cold start",
                cold["status"] == "waiting_for_data",
                "No fatigue prediction is fabricated before labels exist.",
            )
            for i in range(4):
                session(f"donor-{i}", "fixture-donor")
            for i in range(4):
                session(f"training-{i}", player["player_id"])
            trained = learner.train_player(player["player_id"])
            metadata = trained.get("evaluation", {})
            details["learning_evaluation"] = metadata
            check(
                "Training and activation",
                trained["status"] == "activated",
                f"24 hypothetical labels, 4 target sessions; result: {trained['status']}.",
            )
            selection = metadata.get("model_selection", {})
            check(
                "Algorithm comparison",
                bool(selection.get("candidate_results")),
                "Candidates are chosen on an earlier session; the final session remains separate.",
            )
            check(
                "Shared model and player correction",
                any(
                    r["status"] == "evaluated"
                    and "/shared_with_player_residual/" in r["candidate"]
                    for r in selection.get("candidate_results", [])
                ),
                "Other-player candidates were fitted and evaluated using the isolated donor fixtures.",
            )
            check(
                "Session split",
                not bool(
                    set(metadata.get("evaluation_train_session_ids", []))
                    & set(metadata.get("evaluation_unseen_session_ids", []))
                ),
                "No target session is split between outer training and evaluation.",
            )
            names = metadata.get("feature_names", [])
            check(
                "Activity history",
                "history_distance_m" in names,
                "Elapsed/observed duration, distance, speed variation and recent activity enter the candidate features.",
            )
            if public_artifact is not None:
                check(
                    "Public transfer comparison",
                    any(
                        r["status"] == "evaluated"
                        and r["candidate"].endswith("/public_transfer")
                        for r in selection.get("candidate_results", [])
                    ),
                    "Frozen public responses are compared as features; hypothetical current fatigue remains the target.",
                )
            else:
                checks.append(
                    {
                        "feature": "Public transfer comparison",
                        "status": "unavailable",
                        "summary": "Load the public model to test this branch.",
                    }
                )
            before, _ = store.training_snapshot(player["player_id"])
            session("game", player["player_id"], mode="inference")
            after, _ = store.training_snapshot(player["player_id"])
            check(
                "Game label separation",
                len(before) == len(after),
                "Inference measurements create no player answers or supervised targets.",
            )
            try:
                store.label_window(player["player_id"], "game", 30, 8)
                refused = False
            except StoreConflict:
                refused = True
            check(
                "Reject inference labels",
                refused,
                "Game windows cannot receive training answers.",
            )
            active = learner.active_artifact(player["player_id"])
            if active is not None:
                features = after[0]
                original = predict_report(active, features)
                registered = store.active_model(player["player_id"])
                loaded = joblib.load(registered["artifact_path"])
                details["sample_prediction"] = {
                    "predicted_fatigue_0_10": original,
                    "hypothetical_report_0_10": features["fatigue_0_10"],
                    "calculation": explain_report(loaded, features),
                }
                check(
                    "Model persistence",
                    np.isclose(original, predict_report(loaded, features)),
                    "The saved model reproduces its prediction after loading.",
                )
                check(
                    "No answer in prediction inputs",
                    "fatigue_0_10" not in active["metadata"]["feature_names"],
                    "Fatigue is a separate target, never an input.",
                )
                session("training-4", player["player_id"])
                updated = learner.train_player(player["player_id"])
                details["update_result"] = {
                    "status": updated["status"],
                    "evaluation": updated.get("evaluation"),
                }
                check(
                    "Repeated session update",
                    updated["status"] in {"activated", "rejected"},
                    f"New session evaluated; result: {updated['status']}. Rejection preserves the active model.",
                )
            check(
                "Player isolation",
                learner.active_artifact("unseen-player") is None,
                "Another player cannot inherit this player's calibrated model.",
            )
        finally:
            learner.close()
            store.close()

    # Check the actual tactical rules using disclosed stand-alone fixtures.
    base = {
        "player": player,
        "assignment": {
            "role": "Test winger",
            "x_min_m": 40,
            "x_max_m": 80,
            "y_min_m": 0,
            "y_max_m": 15,
            "instructions": [
                {
                    "instruction_id": "width",
                    "instruction": "Keep the assigned width.",
                    "objective": "maintain_width",
                }
            ],
        },
    }
    points = [
        TrackSample(
            timestamp_s=t,
            speed_kmh=7.2,
            total_distance_km=t * 0.002,
            linear_acceleration_mps2=0,
            x_m=60,
            y_m=34,
            gps_accuracy_m=2,
        )
        for t in range(31)
    ]
    settings = Settings(**base)
    outside = tactical_advice(settings, points, Feedback())
    check(
        "Coach target and heatmap",
        bool(outside["recommendations"]),
        "Outside-width fixture produces a measured, coach-linked recommendation.",
    )
    inside = [p.model_copy(update={"y_m": 8}) for p in points]
    check(
        "Correct position",
        not tactical_advice(settings, inside, Feedback())["recommendations"],
        "Inside-width fixture produces no correction.",
    )
    boundary = [p.model_copy(update={"y_m": 15}) for p in points]
    check(
        "GPS boundary uncertainty",
        tactical_advice(settings, boundary, Feedback())["goal_evaluations"][0]["status"]
        == "boundary_uncertainty",
        "Uncertain boundary time is not called a positioning failure.",
    )
    poor = [p.model_copy(update={"gps_accuracy_m": 50}) for p in points]
    check(
        "Poor GPS",
        not tactical_advice(settings, poor, Feedback())["recommendations"],
        "Poor coverage suppresses tactical judgement.",
    )
    check(
        "Fatigue priority",
        tactical_advice(settings, points, Feedback(), fatigue="High")["status"]
        == "load_review_first",
        "Fatigue concerns take priority over extra running.",
    )
    settings.assignment.instructions[0].phase = "in_possession"
    phase_check = tactical_advice(settings, points, Feedback())
    check(
        "Unknown phase",
        phase_check["goal_evaluations"][0]["status"] == "phase_data_required",
        "Possession is not inferred from position.",
    )
    if public_data_path is not None:
        replay = replay_public_evaluation(public_artifact, public_data_path)
        details["public_replay"] = replay
        checks.append(
            {
                "feature": "Public baseline replay",
                "status": replay["status"],
                "summary": replay.get("description", replay.get("reason", "")),
            }
        )
    return {
        "data_origin": "demonstration",
        "simulation_only": True,
        "saved": False,
        "status": "failed"
        if any(c["status"] == "failed" for c in checks)
        else "passed",
        "checks": checks,
        "details": details,
        "description": "Disposable software checks with hypothetical labels. Metrics below do not establish real-player accuracy.",
    }
