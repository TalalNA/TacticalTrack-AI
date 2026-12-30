"""Single-player manager console, movement inference and explicit coaching rules."""

import csv
import hashlib
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field
from sqlalchemy.exc import SQLAlchemyError

from tacticaltrack.ai_store import AIStore, StoreConflict
from tacticaltrack.coaching import Feedback, Settings, StrictModel, TrackSample, suggest
from tacticaltrack.demonstration import (
    DemoFinish,
    DemonstrationLab,
    DemoRestart,
    DemoSave,
    MeasuredWindow,
    WindowInput,
    evaluate,
    example_scenarios,
)
from tacticaltrack.features import (
    FEATURE_NAMES,
    FEATURE_VERSION,
    LABELS,
    Measurement,
    extract_model_features,
)
from tacticaltrack.hardware import (
    ALL_HARDWARE_FEATURES,
    HARDWARE_FEATURE_VERSION,
    fatigue_history_features,
    features_from_track,
)
from tacticaltrack.personal_learning import CONTINUOUS_POLICIES, PersonalLearner
from tacticaltrack.regression import predict_report, predict_report_with_reliability
from tacticaltrack.tactical_advice import coaching_analysis
from tacticaltrack.testing import Inspection, run_checks
from tacticaltrack.testing import inspect as inspect_test


class PredictionRequest(StrictModel):
    player_id: str = Field(min_length=1, max_length=64)
    session_id: str = Field(min_length=1, max_length=64)
    samples: list[Measurement] = Field(min_length=2, max_length=1000)


class AnalysisRequest(StrictModel):
    player_id: str = Field(min_length=1, max_length=64)
    session_id: str = Field(min_length=1, max_length=64)
    source: Literal["sensor", "synthetic"] = "sensor"
    samples: list[TrackSample] = Field(min_length=2, max_length=1000)
    feedback: Feedback = Field(default_factory=Feedback)


class SessionRequest(StrictModel):
    session_id: str = Field(min_length=1, max_length=64)
    mode: Literal["training", "inference"] = "training"


class RestartSession(StrictModel):
    session_id: str = Field(min_length=1, max_length=64)
    new_session_id: str = Field(min_length=1, max_length=64)


class PlayerReport(StrictModel):
    player_id: str = Field(min_length=1, max_length=64)
    session_id: str = Field(min_length=1, max_length=64)
    sample_end_timestamp_s: float = Field(ge=0)
    fatigue_0_10: float = Field(
        ge=0,
        le=10,
        description="Player report: 0 = no fatigue, 10 = maximum fatigue. Training target, never an input feature.",
    )
    reported_by: Literal["player"] = "player"


class CompletedSession(StrictModel):
    session_id: str = Field(min_length=1, max_length=64)
    completed: Literal[True]


class SessionReport(CompletedSession):
    session_rpe_0_10: float = Field(
        ge=0,
        le=10,
        description="Player-reported exertion for the completed session, not current fatigue.",
    )
    reported_by: Literal["player"] = "player"


def create_app(
    model_path: Path | None = None,
    settings_path: Path | None = None,
    reports_path: Path | None = None,
    personal_model_path: Path | None = None,
    public_model_path: Path | None = None,
    session_reports_path: Path | None = None,
    database_url: str | None = None,
    personal_models_root: Path | None = None,
    demo_database_url: str | None = None,
    demo_models_root: Path | None = None,
    shared_learning: tuple[AIStore, PersonalLearner] | None = None,
) -> FastAPI:
    default_model = (
        "models/fatigue.joblib"
        if Path("models/fatigue.joblib").exists()
        else "models/demo-v2.joblib"
    )
    path = (
        model_path
        if model_path is not None
        else Path(os.getenv("TACTICALTRACK_MODEL", default_model))
    )
    lock = RLock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.artifact = None
        app.state.settings = None
        app.state.session_id = None
        app.state.points = []
        app.state.high_since = None
        app.state.last_end = None
        app.state.all_points = []
        app.state.position_phases = {}
        app.state.last_hardware_features = None
        app.state.session_mode = "training"
        app.state.ai_store = None
        app.state.learner = None
        app.state.lab = None
        app.state.personal_model = None
        app.state.public_model = None
        for model_file, attribute, task in [
            (
                personal_model_path
                or Path(
                    os.getenv(
                        "TACTICALTRACK_PERSONAL_MODEL", "models/personal-fatigue.joblib"
                    )
                ),
                "personal_model",
                "window_fatigue",
            ),
            (
                public_model_path
                or Path(
                    os.getenv(
                        "TACTICALTRACK_PUBLIC_MODEL",
                        "models/public-session-rpe-v2.joblib",
                    )
                ),
                "public_model",
                "session_exertion",
            ),
        ]:
            if model_file.exists():
                artifact = joblib.load(model_file)
                metadata = artifact["metadata"]
                if (
                    metadata["task"] != task
                    or metadata["hardware_feature_version"] != HARDWARE_FEATURE_VERSION
                ):
                    raise RuntimeError(
                        "Report model has an incompatible task or hardware feature definition."
                    )
                setattr(app.state, attribute, artifact)
        if settings_path is not None and settings_path.exists():
            app.state.settings = Settings.model_validate_json(settings_path.read_text())
        if path.exists():
            artifact = joblib.load(path)
            metadata = artifact["metadata"]
            if (
                metadata["feature_names"] != FEATURE_NAMES
                or metadata["feature_version"] != FEATURE_VERSION
            ):
                raise RuntimeError(
                    "Model feature contract differs; use a version-2 model or retrain."
                )
            if metadata["data_kind"] not in {"real", "synthetic"}:
                raise RuntimeError("Model has no valid data provenance.")
            if set(artifact["model"].classes_) != set(LABELS):
                raise RuntimeError("Model does not support all fatigue classes.")
            app.state.artifact = artifact
        # Integration player contexts share one durable queue and training worker.
        # Only the owner recovers jobs and closes these resources.
        if shared_learning is not None:
            app.state.ai_store, app.state.learner = shared_learning
            app.state.public_model = app.state.learner.public_artifact
        elif database_url:
            app.state.ai_store = AIStore(database_url)
            app.state.learner = PersonalLearner(
                app.state.ai_store,
                personal_models_root or Path("models/personalized"),
                public_artifact=app.state.public_model,
            )
            app.state.learner.recover()
        if demo_database_url:
            app.state.lab = DemonstrationLab(
                demo_database_url, demo_models_root or Path("models/demonstration")
            )
        try:
            yield
        finally:
            if app.state.lab:
                app.state.lab.close()
            if app.state.learner and shared_learning is None:
                app.state.learner.close()
            if app.state.ai_store and shared_learning is None:
                app.state.ai_store.close()

    app = FastAPI(
        title="TacticalTrack — One Player", version="0.2.0", lifespan=lifespan
    )
    app.mount(
        "/assets",
        StaticFiles(directory=Path(__file__).parent / "static"),
        name="assets",
    )

    @app.exception_handler(StoreConflict)
    async def store_conflict(_, error):
        return JSONResponse(status_code=409, content={"detail": str(error)})

    @app.exception_handler(SQLAlchemyError)
    async def store_unavailable(_, error):
        import logging

        logging.getLogger(__name__).exception(
            "AI database operation failed", exc_info=error
        )
        return JSONResponse(
            status_code=503,
            content={
                "detail": "AI database unavailable; the measurement/report was not confirmed saved."
            },
        )

    def settings_for(player_id):
        settings = app.state.settings
        if settings is None:
            raise HTTPException(428, "Save the player profile and assignment first.")
        if settings.player.player_id != player_id:
            raise HTTPException(
                409,
                "Single-player mode: request ID differs from the configured player.",
            )
        return settings

    def classify(features):
        artifact = app.state.artifact
        if artifact is None:
            return None
        return str(
            artifact["model"].predict(pd.DataFrame([features], columns=FEATURE_NAMES))[
                0
            ]
        )

    def reset_session(session_id=None, mode="training"):
        app.state.session_id = session_id
        app.state.points = []
        app.state.high_since = None
        app.state.last_end = None
        app.state.all_points = []
        app.state.position_phases = {}
        app.state.last_hardware_features = None
        app.state.session_mode = mode

    @app.get("/", include_in_schema=False)
    def console():
        static = Path(__file__).parent / "static"
        content = (static / "index.html").read_text()
        # New code must get a new asset URL even if the browser cached the old
        # testing page. Otherwise a repaired predictor UI can still show stale
        # numbers and old error behavior until a manual cache clear.
        for name in ("learning.js", "ai-tests.js", "learning.css"):
            version = hashlib.sha256((static / name).read_bytes()).hexdigest()[:12]
            content = content.replace(
                f'/assets/{name}"', f'/assets/{name}?v={version}"'
            )
        return HTMLResponse(content, headers={"Cache-Control": "no-store"})

    @app.get("/coach", include_in_schema=False)
    def previous_console():
        # Keep existing bookmarks without maintaining a second test frontend.
        return RedirectResponse("/#featureTests")

    def lab():
        if app.state.lab is None:
            raise HTTPException(503, "Manual demonstration storage is not configured.")
        return app.state.lab

    @app.post("/lab/preview")
    def demo_preview(request: WindowInput):
        try:
            return lab().preview(request)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/lab/windows")
    def save_demo_window(request: DemoSave):
        try:
            return lab().save(request)
        except StoreConflict:
            raise
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/lab/sessions/finish")
    def finish_demo_session(request: DemoFinish):
        return lab().finish(request)

    @app.post("/lab/sessions/restart")
    def restart_demo_session(request: DemoRestart):
        try:
            return lab().restart(request)
        except StoreConflict:
            raise
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/lab/players/{player_id}")
    def demo_learning(player_id: str):
        return {**lab().store.status(player_id), **lab().store.history(player_id)}

    @app.get("/lab/jobs/{job_id}")
    def demo_job(job_id: str):
        job = lab().store.job(job_id)
        if job is None:
            raise HTTPException(404, "Unknown demonstration training job.")
        return job

    @app.get("/lab/scenarios")
    def scenarios(
        session_index: int = Query(default=0, ge=0, le=1000000),
        seed: int = Query(default=42, ge=0, le=2**32 - 1),
    ):
        return {
            "data_origin": "demonstration",
            "description": "Fictional movement/distance teaching examples; not athlete data. Distance varies independently across four sessions.",
            "seed": seed,
            "session_index": session_index,
            "demo_assumptions": {
                "hypothetical_fatigue_increment_per_prior_km": 0.2,
                "not_a_physiological_rule": True,
            },
            "scenarios": example_scenarios(session_index, seed=seed),
        }

    @app.get("/lab/capabilities")
    def testing_capabilities():
        from tacticaltrack.fatigue_models import algorithms

        metadata = (
            app.state.public_model["metadata"] if app.state.public_model else None
        )
        return {
            "algorithms": algorithms(),
            "public_model_loaded": metadata is not None,
            "public_model_metadata": metadata,
            "manual_lab_available": app.state.lab is not None,
            "test_inspection_is_read_only": True,
            "generated_checks_use_temporary_database": True,
        }

    @app.post("/lab/inspect")
    def inspect_ai_features(request: Inspection):
        selected = (
            (app.state.lab.learner if app.state.lab else None)
            if request.prediction_workspace == "demonstration"
            else app.state.learner
        )
        try:
            return inspect_test(
                request, learner=selected, public_artifact=app.state.public_model
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/lab/checks")
    def check_ai_features():
        return run_checks(
            app.state.public_model,
            Path(__file__).resolve().parents[2]
            / "data/public/soccermon/session-features.csv",
        )

    @app.post("/ai/preview")
    def measured_preview(request: MeasuredWindow):
        try:
            return {
                **evaluate(request.player, request.samples, app.state.learner),
                "data_origin": "measured",
            }
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/ai/players/{player_id}/history")
    def measured_history(player_id: str):
        if app.state.ai_store is None:
            raise HTTPException(503, "Measured AI database is not configured.")
        return {
            **app.state.ai_store.status(player_id),
            **app.state.ai_store.history(player_id),
        }

    @app.get("/health")
    def health():
        artifact = app.state.artifact
        registered = (
            app.state.ai_store.active_model(app.state.settings.player.player_id)
            if app.state.ai_store and app.state.settings
            else None
        )
        legacy_personal_ready = bool(
            app.state.personal_model
            and app.state.settings
            and app.state.personal_model["metadata"].get("player_ids")
            == [app.state.settings.player.player_id]
        )
        personal_ready = registered is not None or legacy_personal_ready
        return {
            "status": "ready" if artifact or personal_ready else "model_missing",
            "mode": "single_player",
            "model_loaded": artifact is not None or personal_ready,
            "data_kind": "real"
            if registered
            else (artifact["metadata"]["data_kind"] if artifact else None),
            "feature_version": FEATURE_VERSION,
            "personal_fatigue_model_loaded": personal_ready,
            "active_personal_model_version": registered["version"]
            if registered
            else None,
            "public_session_exertion_model_loaded": app.state.public_model is not None,
            "ai_database_enabled": app.state.ai_store is not None,
            "automatic_personal_learning_enabled": app.state.learner is not None,
            "fatigue_answer_required_for_prediction": False,
        }

    @app.get("/settings")
    def get_settings():
        with lock:
            return app.state.settings.model_dump() if app.state.settings else None

    @app.put("/settings")
    def put_settings(settings: Settings):
        with lock:
            # Changing profile, role or policy invalidates the active analysis history.
            if settings_path is not None:
                settings_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = settings_path.with_suffix(".tmp")
                temporary.write_text(settings.model_dump_json(indent=2))
                temporary.replace(settings_path)
            app.state.settings = settings
            reset_session()
            return {"settings": settings.model_dump(), "session_reset": True}

    @app.post("/session/start")
    def start_session(request: SessionRequest):
        with lock:
            if app.state.settings is None:
                raise HTTPException(428, "Save settings first.")
            if app.state.session_id == request.session_id:
                if app.state.session_mode != request.mode:
                    raise HTTPException(409, "An active session cannot change mode.")
                # A retried start must not erase the already accepted effort,
                # standing or half-time history used by the fatigue model.
                return {
                    "session_id": request.session_id,
                    "status": "already_active",
                    "mode": request.mode,
                    "fatigue_answer_required_for_prediction": False,
                }
            if app.state.ai_store:
                previous = app.state.ai_store.session(
                    app.state.settings.player.player_id, request.session_id
                )
                if previous:
                    raise HTTPException(
                        409,
                        "Stored session history cannot be resumed after reset/restart; use a new session ID.",
                    )
            reset_session(request.session_id, request.mode)
            return {
                "session_id": request.session_id,
                "status": "started",
                "mode": request.mode,
                "fatigue_answer_required_for_prediction": False,
            }

    @app.post("/predict", deprecated=True)
    def predict(request: PredictionRequest):
        # Kept for the existing C# integration; inputs are the original SI schema.
        with lock:
            if app.state.artifact is None:
                raise HTTPException(503, "No compatible trained model loaded.")
            settings = settings_for(request.player_id)
            try:
                features = extract_model_features(
                    request.samples,
                    settings.player.height_cm,
                    settings.player.weight_kg,
                )
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            metadata = app.state.artifact["metadata"]
            return {
                "player_id": request.player_id,
                "session_id": request.session_id,
                "timestamp_s": request.samples[-1].timestamp_s,
                "fatigue": classify(features),
                "data_kind": metadata["data_kind"],
                "demo_only": metadata["data_kind"] == "synthetic",
                "feature_version": FEATURE_VERSION,
                "features": features,
            }

    @app.post("/analyze")
    def analyze(request: AnalysisRequest):
        started = perf_counter()
        with lock:
            settings = settings_for(request.player_id)
            if request.session_id != app.state.session_id:
                raise HTTPException(
                    409,
                    "Start this session with POST /session/start before sending data.",
                )
            if any(
                p.x_m > settings.assignment.pitch_length_m
                or p.y_m > settings.assignment.pitch_width_m
                for p in request.samples
            ):
                raise HTTPException(
                    422,
                    "Position lies outside the configured pitch. Convert GPS to pitch coordinates first.",
                )
            try:
                features = extract_model_features(
                    [s.measurement() for s in request.samples],
                    settings.player.height_cm,
                    settings.player.weight_kg,
                )
                hardware = features_from_track(request.samples, settings.player)
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            end = request.samples[-1].timestamp_s
            last_end = app.state.last_end
            if last_end is not None and end <= last_end:
                raise HTTPException(
                    409,
                    "Duplicate or stale window; send a newer measurement or start a new session.",
                )
            # Reject altered overlapping samples so replay cannot rewrite heatmap history.
            previous = {p.timestamp_s: p for p in app.state.points}
            if any(
                p.timestamp_s in previous and p != previous[p.timestamp_s]
                for p in request.samples
            ):
                raise HTTPException(
                    409, "Overlapping samples differ from accepted measurements."
                )
            new = [
                p
                for p in request.samples
                if last_end is None or p.timestamp_s > last_end
            ]
            if len(app.state.all_points) + len(new) > 50000:
                raise HTTPException(
                    422,
                    "Session limit of 50,000 processed points reached; start a new session.",
                )
            if (
                app.state.points
                and new[0].total_distance_km < app.state.points[-1].total_distance_km
            ):
                raise HTTPException(422, "Session distance decreased across requests.")
            # Construct history before predicting/storing, from prior accepted
            # telemetry plus the new prefix only. No labels or future samples.
            hardware.update(fatigue_history_features([*app.state.all_points, *new]))
            artifact = app.state.artifact
            # Do not run a synthetic classifier just to discard its prediction
            # on every real sensor request. /predict compatibility stays intact.
            can_classify = artifact is not None and (
                request.source == "synthetic"
                or artifact["metadata"]["data_kind"] == "real"
            )
            fatigue = classify(features) if can_classify else None
            fatigue_estimator = "legacy_movement_classifier" if can_classify else None
            demo_only = request.source == "synthetic" or bool(
                fatigue_estimator
                and artifact
                and artifact["metadata"]["data_kind"] == "synthetic"
            )
            personal_prediction = None
            personal_reliability = {"available": False, "calibrated_confidence": False}
            personal_error = None
            personal_model = None
            if app.state.learner:
                try:
                    personal_model = app.state.learner.active_artifact(
                        request.player_id
                    )
                except (ValueError, OSError, EOFError) as error:
                    # Collection must remain available if a registered artifact
                    # is missing or declares unsupported numerical semantics.
                    personal_error = str(error)
            if personal_model is None and app.state.personal_model is not None:
                legacy_personal = app.state.personal_model
                ids = legacy_personal["metadata"].get("player_ids", [])
                if (
                    ids == [request.player_id]
                    and legacy_personal["metadata"].get("data_origin", "measured")
                    == "measured"
                ):
                    personal_model = legacy_personal
                else:
                    personal_error = "The file-based model is not bound to this player; retrain or use the AI database registry."
            if personal_model is not None:
                try:
                    personal_prediction, personal_reliability = (
                        predict_report_with_reliability(personal_model, hardware)
                    )
                except ValueError as error:
                    personal_error = str(error)
                # Continuous personal models keep the initial calibration gate, then learn
                # from real feedback. The latest error describes saved earlier
                # forecasts, not a new held-out promotion test for this refit.
                if personal_prediction is not None and (
                    personal_model["metadata"].get("beats_mean_baseline", False)
                    or (
                        personal_model["metadata"].get("learning_policy")
                        in CONTINUOUS_POLICIES
                        and personal_model["metadata"].get(
                            "initial_calibration_passed", False
                        )
                    )
                ):
                    fatigue = (
                        "Normal"
                        if personal_prediction <= 3
                        else ("Moderate" if personal_prediction <= 6 else "High")
                    )
                    fatigue_estimator = "personal_report_regressor"
                    demo_only = request.source == "synthetic"
            # A simulation cannot be joined to real telemetry in the same history.
            if last_end is not None and request.source != app.state.source:
                raise HTTPException(
                    409, "Start a new session when switching sensor/synthetic sources."
                )
            model_version = (
                personal_model["metadata"].get("model_version")
                if personal_model
                else None
            )
            stored_window_id = None
            if app.state.ai_store and request.source == "sensor":
                stored_window_id = app.state.ai_store.record_window(
                    player_id=request.player_id,
                    session_id=request.session_id,
                    mode=app.state.session_mode,
                    profile=settings.player.model_dump(),
                    timestamp_s=end,
                    features=hardware,
                    samples=[
                        p.model_dump()
                        for p in request.samples
                        if p.timestamp_s >= end - 30
                    ],
                    prediction=personal_prediction
                    if fatigue_estimator == "personal_report_regressor"
                    else None,
                    model_version=model_version,
                )
            continuous = last_end is not None and end - last_end <= 15
            if fatigue == "High" and not demo_only:
                if app.state.high_since is None or not continuous:
                    app.state.high_since = end
            else:
                app.state.high_since = None
            persistent = (
                app.state.high_since is not None
                and end - app.state.high_since
                >= settings.policy.persistent_high_seconds
            )
            app.state.points = [
                p for p in [*app.state.points, *new] if p.timestamp_s >= end - 300
            ][-5000:]
            app.state.all_points.extend(new)
            app.state.last_hardware_features = hardware
            app.state.source = request.source
            app.state.last_end = end
            feedback = request.feedback
            for point in new:
                app.state.position_phases[point.timestamp_s] = feedback.play_phase
            app.state.position_phases = {
                p.timestamp_s: app.state.position_phases.get(p.timestamp_s, "unknown")
                for p in app.state.points
            }
            coaching = coaching_analysis(
                settings,
                app.state.points,
                feedback,
                phases=app.state.position_phases,
                fatigue=fatigue,
                fatigue_estimate=personal_prediction,
                model_version=model_version,
                persistent_high=persistent,
                demo_only=demo_only,
                movement_features=hardware,
            )
            return {
                "player_id": request.player_id,
                "session_id": request.session_id,
                "timestamp_s": end,
                "fatigue": fatigue,
                "demo_only": demo_only,
                "telemetry_source": request.source,
                "model_data_kind": "real"
                if fatigue_estimator == "personal_report_regressor"
                else (
                    artifact["metadata"]["data_kind"]
                    if artifact and fatigue_estimator
                    else None
                ),
                "fatigue_estimator": fatigue_estimator,
                "hardware_features": hardware,
                "hardware_feature_version": HARDWARE_FEATURE_VERSION,
                "estimated_personal_fatigue_0_10": personal_prediction,
                "personal_prediction_reliability": personal_reliability,
                "personal_model_error": personal_error,
                "personal_model_inputs": personal_model["metadata"]["feature_names"]
                if personal_model
                else [],
                "personal_model_version": model_version,
                "stored_window_id": stored_window_id,
                "session_mode": app.state.session_mode,
                "fatigue_answer_required_for_prediction": False,
                "personal_model_experimental": True,
                "persistent_high": persistent,
                "bmi_kg_m2": round(
                    settings.player.weight_kg / (settings.player.height_cm / 100) ** 2,
                    2,
                ),
                "metrics": {
                    "current_speed_kmh": features["current_speed_mps"] * 3.6,
                    "mean_speed_kmh": features["mean_speed_mps"] * 3.6,
                    "total_distance_km": features["total_distance_m"] / 1000,
                    "window_distance_km": features["window_distance_m"] / 1000,
                    "height_cm": settings.player.height_cm,
                    "weight_kg": settings.player.weight_kg,
                },
                **coaching,
                "injury_risk_probability": None,
                "processing_ms": round((perf_counter() - started) * 1000, 2),
            }

    @app.post("/feedback")
    def review_feedback(feedback: Feedback):
        with lock:
            if app.state.settings is None and not (
                feedback.unresponsive or feedback.pain_or_dizziness
            ):
                raise HTTPException(428, "Save the player profile first.")
            return {
                "suggestions": suggest(
                    app.state.settings,
                    feedback,
                    {"sufficient_quality": False},
                    None,
                    False,
                    False,
                )
            }

    @app.post("/reports")
    def record_player_report(report: PlayerReport):
        with lock:
            settings_for(report.player_id)
            if app.state.ai_store:
                saved = app.state.ai_store.label_window(
                    report.player_id,
                    report.session_id,
                    report.sample_end_timestamp_s,
                    report.fatigue_0_10,
                )
                job = (
                    app.state.learner.schedule(report.player_id)
                    if saved["session_completed"]
                    else None
                )
                return {
                    "saved": True,
                    "storage": "database",
                    "window_id": saved["window_id"],
                    "training_job_id": job,
                    "fatigue_is_training_target": True,
                }
            if (
                report.session_id != app.state.session_id
                or app.state.last_hardware_features is None
            ):
                raise HTTPException(
                    409, "Analyze this active session window before attaching a report."
                )
            if app.state.source != "sensor":
                raise HTTPException(
                    422,
                    "Synthetic measurements cannot be saved as real training reports.",
                )
            if abs(report.sample_end_timestamp_s - app.state.last_end) > 0.001:
                raise HTTPException(
                    409,
                    "The report must refer to the latest analyzed measurement window.",
                )
            if reports_path is None:
                raise HTTPException(503, "No report storage path was configured.")
            reports_path.parent.mkdir(parents=True, exist_ok=True)
            if reports_path.exists():
                with reports_path.open(newline="") as handle:
                    for row in csv.DictReader(handle):
                        if (
                            row["player_id"] == report.player_id
                            and row["session_id"] == report.session_id
                            and abs(
                                float(row["sample_end_timestamp_s"])
                                - report.sample_end_timestamp_s
                            )
                            <= 0.001
                        ):
                            raise HTTPException(
                                409,
                                "A report already exists for this player/session/window.",
                            )
            row = {
                **report.model_dump(),
                "source": "sensor",
                "feature_version": HARDWARE_FEATURE_VERSION,
                **app.state.last_hardware_features,
            }
            columns = [
                *PlayerReport.model_fields,
                "source",
                "feature_version",
                *ALL_HARDWARE_FEATURES,
            ]
            new_file = not reports_path.exists() or reports_path.stat().st_size == 0
            with reports_path.open("a", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                if new_file:
                    writer.writeheader()
                # Preserve the legacy CSV schema; database learning also keeps
                # the separately versioned cumulative-history features.
                writer.writerow({name: row[name] for name in columns})
            return {
                "saved": True,
                "fatigue_is_training_target": True,
                "message": "Report paired with measured motion features; the target was not fed into the prediction.",
            }

    @app.post("/session/finish")
    def finish_ai_session(request: CompletedSession):
        with lock:
            if not app.state.ai_store:
                raise HTTPException(503, "AI database storage is not configured.")
            if app.state.settings is None:
                raise HTTPException(428, "Configure the player first.")
            player_id = app.state.settings.player.player_id
            mode = app.state.ai_store.complete_session(player_id, request.session_id)
            job = app.state.learner.schedule(player_id) if mode == "training" else None
            if app.state.session_id == request.session_id:
                reset_session()
            return {
                "session_id": request.session_id,
                "status": "completed",
                "mode": mode,
                "training_job_id": job,
                "training_is_automatic": mode == "training",
            }

    @app.post("/session/restart")
    def restart_training_session(request: RestartSession):
        with lock:
            if not app.state.ai_store or app.state.settings is None:
                raise HTTPException(428, "Configure the player and AI database first.")
            if app.state.session_id and app.state.session_mode != "training":
                raise HTTPException(409, "Finish the game before restarting training.")
            player_id = app.state.settings.player.player_id
            if (
                request.session_id == request.new_session_id
                or app.state.ai_store.session(player_id, request.new_session_id)
            ):
                raise HTTPException(409, "The new session ID must be unused.")
            previous = app.state.ai_store.abandon_training_session(
                player_id, request.session_id
            )
            reset_session(request.new_session_id, "training")
            return {
                "new_session_id": request.new_session_id,
                "previous_session_status": previous,
                "previous_experience_preserved": True,
                "training_job_id": None,
            }

    @app.get("/ai/players/{player_id}/learning")
    def learning_status(player_id: str):
        if not app.state.ai_store:
            raise HTTPException(503, "AI database storage is not configured.")
        return app.state.ai_store.status(player_id)

    @app.post("/ai/players/{player_id}/retrain")
    def retrain_player(player_id: str):
        settings_for(player_id)
        if not app.state.learner:
            raise HTTPException(503, "AI database storage is not configured.")
        return {"training_job_id": app.state.learner.schedule(player_id)}

    @app.get("/ai/training-jobs/{job_id}")
    def training_job(job_id: str):
        if not app.state.ai_store:
            raise HTTPException(503, "AI database storage is not configured.")
        job = app.state.ai_store.job(job_id)
        if job is None:
            raise HTTPException(404, "Unknown AI training job.")
        return job

    @app.post("/session/exertion")
    def estimate_completed_session(request: CompletedSession):
        with lock:
            if request.session_id != app.state.session_id or not app.state.all_points:
                raise HTTPException(409, "No measurements for this active session.")
            if app.state.source != "sensor":
                raise HTTPException(
                    422, "The public-data model requires actual sensor measurements."
                )
            if app.state.public_model is None:
                raise HTTPException(503, "No public session-exertion model is loaded.")
            try:
                features = features_from_track(
                    app.state.all_points, app.state.settings.player, window_seconds=None
                )
                if features["duration_s"] < 600:
                    raise ValueError(
                        "This is a whole-session model; at least ten minutes of measurements are required."
                    )
                prediction = predict_report(app.state.public_model, features)
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            metadata = app.state.public_model["metadata"]
            outside_ranges = [
                name
                for name, bounds in metadata.get("training_feature_ranges", {}).items()
                if features.get(name) is not None
                and not bounds["min"] <= features[name] <= bounds["max"]
            ]
            return {
                "estimated_session_exertion_0_10": prediction,
                "scope": "completed_session",
                "instantaneous_fatigue": None,
                "experimental_only": True,
                "features_outside_training_range": outside_ranges,
                "use_for_live_substitution_decisions": False,
                "beats_mean_baseline": metadata["beats_mean_baseline"],
                "model_inputs": metadata["feature_names"],
                "features_used": {n: features[n] for n in metadata["feature_names"]},
                "provenance": metadata["provenance"],
            }

    @app.post("/session/report")
    def record_completed_session_report(report: SessionReport):
        with lock:
            if report.session_id != app.state.session_id or not app.state.all_points:
                raise HTTPException(409, "No measurements for this active session.")
            if app.state.source != "sensor":
                raise HTTPException(
                    422, "Session training reports require actual sensor measurements."
                )
            if session_reports_path is None:
                raise HTTPException(503, "No session report storage was configured.")
            try:
                features = features_from_track(
                    app.state.all_points, app.state.settings.player, window_seconds=None
                )
                if features["duration_s"] < 600:
                    raise ValueError(
                        "At least ten minutes of observations are required for a whole-session report."
                    )
            except ValueError as error:
                raise HTTPException(422, str(error)) from error
            player_id = app.state.settings.player.player_id
            if session_reports_path.exists():
                with session_reports_path.open(newline="") as handle:
                    if any(
                        row["player_id"] == player_id
                        and row["session_id"] == report.session_id
                        for row in csv.DictReader(handle)
                    ):
                        raise HTTPException(
                            409,
                            "A report already exists for this completed player session.",
                        )
            row = {
                "player_id": player_id,
                "session_id": report.session_id,
                "source": "sensor",
                "feature_version": HARDWARE_FEATURE_VERSION,
                "session_rpe_0_10": report.session_rpe_0_10,
                **features,
            }
            session_reports_path.parent.mkdir(parents=True, exist_ok=True)
            new_file = (
                not session_reports_path.exists()
                or session_reports_path.stat().st_size == 0
            )
            with session_reports_path.open("a", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "player_id",
                        "session_id",
                        "source",
                        "feature_version",
                        "session_rpe_0_10",
                        *ALL_HARDWARE_FEATURES,
                    ],
                )
                if new_file:
                    writer.writeheader()
                # Keep the existing session CSV schema; personal-only workload
                # inputs are stored in the AI database, not appended to v2 CSVs.
                writer.writerow({name: row[name] for name in writer.fieldnames})
            return {
                "saved": True,
                "scope": "completed_session",
                "target": "session_rpe_0_10",
            }

    @app.get("/demo")
    def demo():
        # Artificial measurements only; coordinates are already pitch-relative.
        with lock:
            settings = app.state.settings
            player_id = settings.player.player_id if settings else "1"
            assignment = (
                settings.assignment
                if settings
                else Settings(
                    player={"player_id": "1", "height_cm": 180, "weight_kg": 75}
                ).assignment
            )
            points = []
            distance = 0.0
            for t in range(31):
                speed = 10 + 2 * math.sin(t / 4)
                if t:
                    distance += speed / 3.6 / 1000
                points.append(
                    {
                        "timestamp_s": t,
                        "speed_kmh": speed,
                        "total_distance_km": distance,
                        "linear_acceleration_mps2": 0.1,
                        "x_m": assignment.pitch_length_m * 0.3 + t * 0.1,
                        "y_m": assignment.pitch_width_m * 0.5,
                        "gps_accuracy_m": 3,
                    }
                )
            return {
                "player_id": player_id,
                "session_id": "demo-session",
                "source": "synthetic",
                "samples": points,
                "feedback": {"forward_lane": "blocked"},
            }

    @app.get("/methodology", include_in_schema=False)
    def methodology():
        return FileResponse(
            Path(__file__).parent / "static" / "methodology.md", media_type="text/plain"
        )

    @app.get("/prediction-equation", include_in_schema=False)
    def prediction_equation():
        return FileResponse(
            Path(__file__).parent / "static" / "prediction-equation.md",
            media_type="text/plain",
        )

    return app


app = create_app(
    settings_path=Path(
        os.getenv("TACTICALTRACK_SETTINGS", "data/player-settings.json")
    ),
    reports_path=Path(
        os.getenv("TACTICALTRACK_REPORTS", "data/collected/fatigue-reports.csv")
    ),
    session_reports_path=Path(
        os.getenv("TACTICALTRACK_SESSION_REPORTS", "data/collected/session-reports.csv")
    ),
    database_url=os.getenv(
        "TACTICALTRACK_DATABASE_URL",
        f"sqlite:///{Path('data/ai-training.sqlite3').resolve()}",
    ),
    personal_models_root=Path(
        os.getenv("TACTICALTRACK_PERSONAL_MODELS_ROOT", "models/personalized")
    ),
    demo_database_url=os.getenv(
        "TACTICALTRACK_DEMO_DATABASE_URL",
        f"sqlite:///{Path('data/demonstration/ai-demo.sqlite3').resolve()}",
    ),
    demo_models_root=Path(
        os.getenv("TACTICALTRACK_DEMO_MODELS_ROOT", "models/demonstration")
    ),
)
