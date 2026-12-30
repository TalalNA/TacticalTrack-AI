"""Explicitly fictional manual experiments, isolated from measured-player AI."""

import hashlib
import json
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from tacticaltrack.ai_store import AIStore
from tacticaltrack.coaching import PlayerProfile, StrictModel, TrackSample
from tacticaltrack.features import extract_features
from tacticaltrack.hardware import features_from_track
from tacticaltrack.personal_learning import PersonalLearner
from tacticaltrack.recovery import RECOVERY_FEATURES
from tacticaltrack.regression import explain_report, predict_report_with_reliability


class ManualControls(StrictModel):
    target_speed_kmh: float = Field(default=14, ge=0, le=36)
    acceleration_mps2: float = Field(default=1.5, ge=0.1, le=5)
    deceleration_mps2: float = Field(default=1.8, ge=0.1, le=5)
    cycles: int = Field(default=2, ge=1, le=6)
    duration_s: int = Field(default=30, ge=10, le=30)
    distance_before_km: float = Field(default=0, ge=0, le=100)
    start_x_m: float = Field(default=20, ge=0, le=105)
    start_y_m: float = Field(default=34, ge=0, le=68)
    movement: Literal["lengthwise", "widthwise"] = "lengthwise"
    gps_accuracy_m: float = Field(default=2, gt=0, le=50)


class WindowInput(StrictModel):
    player: PlayerProfile
    controls: ManualControls | None = None
    samples: list[TrackSample] | None = Field(
        default=None, min_length=2, max_length=1000
    )

    @model_validator(mode="after")
    def one_input(self):
        if (self.controls is None) == (self.samples is None):
            raise ValueError("Provide manual controls OR a sample array, not both.")
        return self


class MeasuredWindow(StrictModel):
    player: PlayerProfile
    samples: list[TrackSample] = Field(min_length=2, max_length=1000)


class DemoSave(WindowInput):
    session_id: str = Field(min_length=1, max_length=64)
    mode: Literal["training", "inference"]
    timestamp_offset_s: float = Field(default=0, ge=0)
    fatigue_0_10: float | None = Field(default=None, ge=0, le=10)

    @model_validator(mode="after")
    def appropriate_label(self):
        if self.mode == "training" and self.fatigue_0_10 is None:
            raise ValueError(
                "Training needs the hypothetical/player fatigue answer for this window."
            )
        if self.mode == "inference" and self.fatigue_0_10 is not None:
            raise ValueError("Prediction must not receive a fatigue answer.")
        return self


class DemoFinish(StrictModel):
    player_id: str = Field(min_length=1, max_length=64)
    session_id: str = Field(min_length=1, max_length=64)


class DemoRestart(DemoFinish):
    new_session_id: str = Field(min_length=1, max_length=64)


def make_samples(controls):
    """A disclosed manual shuttle example, not simulated physiological truth."""
    c = controls
    cycle_duration = c.duration_s / c.cycles
    requested_peak = c.target_speed_kmh / 3.6
    peak = min(
        requested_peak,
        cycle_duration / (1 / c.acceleration_mps2 + 1 / c.deceleration_mps2),
    )
    values = []
    distance_m = 0.0
    previous_speed = 0.0
    span = 105 if c.movement == "lengthwise" else 68
    start = c.start_x_m if c.movement == "lengthwise" else c.start_y_m
    for t in range(c.duration_s + 1):
        phase = t % cycle_duration if t < c.duration_s else cycle_duration
        speed = max(
            0.0,
            min(
                peak,
                c.acceleration_mps2 * phase,
                c.deceleration_mps2 * (cycle_duration - phase),
            ),
        )
        if t:
            distance_m += 0.5 * (previous_speed + speed)
        # Reflect the path at touchlines rather than teleport across a boundary.
        path = (start + distance_m) % (2 * span)
        position = path if path <= span else 2 * span - path
        values.append(
            TrackSample(
                timestamp_s=t,
                speed_kmh=speed * 3.6,
                total_distance_km=c.distance_before_km + distance_m / 1000,
                linear_acceleration_mps2=speed - previous_speed if t else 0,
                x_m=position if c.movement == "lengthwise" else c.start_x_m,
                y_m=position if c.movement == "widthwise" else c.start_y_m,
                gps_accuracy_m=c.gps_accuracy_m,
            )
        )
        previous_speed = speed
    return values


def evaluate(player, samples, learner):
    extract_features(
        [s.measurement() for s in samples]
    )  # same window-quality checks as /analyze
    features = features_from_track(samples, player)
    artifact = learner.active_artifact(player.player_id) if learner else None
    prediction = None
    reliability = {"available": False, "calibrated_confidence": False}
    error = None
    if artifact:
        try:
            prediction, reliability = predict_report_with_reliability(
                artifact, features
            )
        except ValueError as exc:
            error = str(exc)
    metadata = artifact["metadata"] if artifact else {}
    used = {name: features.get(name) for name in metadata.get("feature_names", [])}
    fingerprint = hashlib.sha256(
        json.dumps(
            {"features": used, "model_version": metadata.get("model_version")},
            sort_keys=True,
            allow_nan=False,
        ).encode()
    ).hexdigest()[:16]
    outside = [
        name
        for name, bounds in metadata.get("training_feature_ranges", {}).items()
        if features.get(name) is not None
        and not bounds["min"] <= features[name] <= bounds["max"]
    ]
    return {
        "features": features,
        "samples": [s.model_dump() for s in samples],
        "prediction_0_10": prediction,
        "prediction_reliability": reliability,
        "prediction_error": error,
        "fatigue_class": None
        if prediction is None
        else (
            "Normal" if prediction <= 3 else ("Moderate" if prediction <= 6 else "High")
        ),
        "model_version": metadata.get("model_version"),
        "model_inputs": metadata.get("feature_names", []),
        "model_input_values": used,
        "input_fingerprint": fingerprint,
        "feature_fingerprint": hashlib.sha256(
            json.dumps(features, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()[:16],
        "recovery_inputs_used": [name for name in RECOVERY_FEATURES if name in used],
        "training_workload_coverage": metadata.get("training_workload_coverage"),
        "calculation": explain_report(artifact, features)
        if artifact and prediction is not None
        else None,
        "constant_training_inputs": [
            name
            for name, bounds in metadata.get("training_feature_ranges", {}).items()
            if bounds["min"] == bounds["max"]
        ],
        "features_outside_training_range": outside,
        "fatigue_answer_sent_to_predictor": False,
        "metrics": {
            "mean_speed_kmh": features["mean_speed_mps"] * 3.6,
            "max_speed_kmh": features["max_speed_mps"] * 3.6,
            "distance_km": features["distance_from_speed_m"] / 1000,
            "peak_acceleration_mps2": features["peak_acceleration_mps2"],
            "peak_deceleration_mps2": features["peak_deceleration_mps2"],
            "turns": features["turns_over_45_deg"],
        },
    }


class DemonstrationLab:
    def __init__(self, database_url, models_root):
        self.store = AIStore(database_url, data_origin="demonstration")
        self.learner = PersonalLearner(self.store, models_root)
        self.learner.recover()

    def preview(self, request):
        samples = (
            request.samples
            if request.samples is not None
            else make_samples(request.controls)
        )
        result = evaluate(request.player, samples, self.learner)
        if request.controls:
            c = request.controls
            effective = (
                min(
                    c.target_speed_kmh / 3.6,
                    (c.duration_s / c.cycles)
                    / (1 / c.acceleration_mps2 + 1 / c.deceleration_mps2),
                )
                * 3.6
            )
            result["requested_peak_kmh"] = c.target_speed_kmh
            result["attainable_peak_kmh"] = effective
            result["requested_speed_capped"] = effective < c.target_speed_kmh - 1e-8
        return {**result, "data_origin": "demonstration"}

    def save(self, request):
        result = self.preview(request)
        samples = [TrackSample(**s) for s in result["samples"]]
        # Unique offsets let a manual session contain multiple editable windows.
        samples = [
            s.model_copy(
                update={"timestamp_s": s.timestamp_s + request.timestamp_offset_s}
            )
            for s in samples
        ]
        window_id = self.store.record_window(
            player_id=request.player.player_id,
            session_id=request.session_id,
            mode=request.mode,
            profile=request.player.model_dump(),
            timestamp_s=samples[-1].timestamp_s,
            features=result["features"],
            samples=[s.model_dump() for s in samples],
            prediction=result["prediction_0_10"],
            model_version=result["model_version"],
        )
        if request.mode == "training":
            self.store.label_window(
                request.player.player_id,
                request.session_id,
                samples[-1].timestamp_s,
                request.fatigue_0_10,
            )
        return {
            **result,
            "window_id": window_id,
            "reported_fatigue": request.fatigue_0_10,
            "session_id": request.session_id,
            "mode": request.mode,
            "saved": True,
        }

    def finish(self, request):
        mode = self.store.complete_session(request.player_id, request.session_id)
        job = self.learner.schedule(request.player_id) if mode == "training" else None
        return {
            "mode": mode,
            "training_job_id": job,
            "status": "completed",
            "data_origin": "demonstration",
        }

    def restart(self, request):
        if request.session_id == request.new_session_id or self.store.session(
            request.player_id, request.new_session_id
        ):
            raise ValueError(
                "Choose a new unused session ID for the restarted session."
            )
        previous = self.store.abandon_training_session(
            request.player_id, request.session_id
        )
        return {
            "new_session_id": request.new_session_id,
            "previous_session_status": previous,
            "previous_experience_preserved": True,
            "training_job_id": None,
            "data_origin": "demonstration",
        }

    def close(self):
        self.learner.close()
        self.store.close()


def example_scenarios(session_index=0, *, seed=42):
    # Fictional teaching examples, not a physiological fatigue formula. Rotate
    # distance independently across four sessions so each movement has all four
    # prior distances, rather than only making faster movement longer.
    if not 0 <= seed <= 2**32 - 1 or session_index < 0:
        raise ValueError("Use a nonnegative session index and a 32-bit seed.")
    levels = np.array([0.0, 2.0, 5.0, 10.0])
    np.random.default_rng(seed).shuffle(levels)
    return [
        {
            "target_speed_kmh": speed,
            "acceleration_mps2": acceleration,
            "deceleration_mps2": braking,
            "cycles": cycles,
            "distance_before_km": float(levels[(index + session_index) % 4]),
            "fatigue_0_10": round(
                fatigue + 0.2 * float(levels[(index + session_index) % 4]), 2
            ),
        }
        for index, (speed, acceleration, braking, cycles, fatigue) in enumerate(
            [
                (6, 0.6, 0.7, 1, 1),
                (10, 1, 1.1, 1, 2.2),
                (14, 1.5, 1.8, 2, 3.8),
                (18, 2, 2.2, 2, 5.2),
                (24, 2.8, 3, 3, 6.8),
                (30, 3.5, 4, 3, 8),
            ]
        )
    ]
