"""Backend-facing API. The independent developer console remains in api.py.

Each player gets the existing, tested analysis handlers and their own live state.
All players share one measured-data store and one training queue. Child apps are
lifespan containers only: their test routes are never mounted on this service.
"""

import asyncio
import hashlib
import os
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from threading import RLock
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi import Path as ApiPath
from fastapi.routing import APIRoute
from pydantic import Field
from sqlalchemy import text
from starlette.concurrency import run_in_threadpool

from tacticaltrack.api import (
    AnalysisRequest,
    CompletedSession,
    PlayerReport,
    RestartSession,
    SessionRequest,
    create_app,
)
from tacticaltrack.coaching import Feedback, Settings, StrictModel, TrackSample

PlayerID = Annotated[str, ApiPath(min_length=1, max_length=64)]
SessionID = Annotated[str, ApiPath(min_length=1, max_length=64)]


class SensorWindow(StrictModel):
    """IDs come from the URL; integration accepts genuine measurements only."""

    samples: list[TrackSample] = Field(min_length=2, max_length=1000)
    feedback: Feedback = Field(default_factory=Feedback)


class FatigueReport(StrictModel):
    sample_end_timestamp_s: float = Field(ge=0)
    fatigue_0_10: float = Field(ge=0, le=10)


class NewSession(StrictModel):
    new_session_id: str = Field(min_length=1, max_length=64)


def _check_storage_boundary(root: Path):
    """Catch accidental reuse of the console's writable directories/files."""
    console_paths = [
        ("TACTICALTRACK_SETTINGS", "data/player-settings.json"),
        ("TACTICALTRACK_REPORTS", "data/collected/fatigue-reports.csv"),
        ("TACTICALTRACK_SESSION_REPORTS", "data/collected/session-reports.csv"),
        ("TACTICALTRACK_PERSONAL_MODELS_ROOT", "models/personalized"),
        ("TACTICALTRACK_DEMO_MODELS_ROOT", "models/demonstration"),
    ]
    paths = [Path(os.getenv(key, default)).resolve() for key, default in console_paths]
    from sqlalchemy.engine import make_url

    for key, default in [
        ("TACTICALTRACK_DATABASE_URL", "sqlite:///data/ai-training.sqlite3"),
        (
            "TACTICALTRACK_DEMO_DATABASE_URL",
            "sqlite:///data/demonstration/ai-demo.sqlite3",
        ),
    ]:
        url = make_url(os.getenv(key, default))
        if url.get_backend_name() == "sqlite" and url.database not in (
            None,
            ":memory:",
        ):
            paths.append(Path(url.database).resolve())
    if any(root.is_relative_to(p) or p.is_relative_to(root) for p in paths):
        raise ValueError("Integration storage must be separate from console storage.")


class PlayerContext:
    """Serialize a player's configuration, live analysis and retry bookkeeping."""

    def __init__(self, app):
        self.app = app
        self.lock = RLock()
        self.routes = {
            (method, route.path): route.endpoint
            for route in app.routes
            if isinstance(route, APIRoute)
            for method in route.methods
        }
        self.last_window = None
        self.last_result = None

    def call(self, method, path, *args):
        return self.routes[method, path](*args)

    def configure(self, player_id, settings):
        with self.lock:
            if player_id != settings.player.player_id:
                raise HTTPException(
                    422, "URL player ID must match settings.player.player_id."
                )
            if self.app.state.settings == settings:
                return {"settings": settings.model_dump(), "session_reset": False}
            if self.app.state.session_id is not None:
                raise HTTPException(
                    409, "Finish the active session before changing settings."
                )
            return self.call("PUT", "/settings", settings)

    def start(self, request):
        with self.lock:
            current = self.app.state.session_id
            if current is not None:
                if (
                    current == request.session_id
                    and self.app.state.session_mode == request.mode
                ):
                    return {
                        "session_id": current,
                        "mode": request.mode,
                        "status": "already_active",
                    }
                raise HTTPException(
                    409, "This player already has an active session; finish it first."
                )
            # Session history is in memory. After a process restart an incomplete
            # stored session must not silently resume with incomplete features.
            settings = self.app.state.settings
            if settings and self.app.state.ai_store.session(
                settings.player.player_id, request.session_id
            ):
                raise HTTPException(
                    409, "Stored session ID cannot be resumed; use a new ID."
                )
            result = self.call("POST", "/session/start", request)
            self.last_window = self.last_result = None
            return result

    def analyze(self, player_id, session_id, window):
        with self.lock:
            self.require_active(session_id)
            request = AnalysisRequest(
                player_id=player_id, session_id=session_id, **window.model_dump()
            )
            # Only the latest identical request is replayable. Changed/stale data
            # follows the existing overlap/ordering checks and cannot rewrite history.
            signature = hashlib.sha256(request.model_dump_json().encode()).hexdigest()
            if signature == self.last_window:
                return {**self.last_result, "replayed": True}
            result = self.call("POST", "/analyze", request)
            self.last_window, self.last_result = signature, result
            return {**result, "replayed": False}

    def require_active(self, session_id):
        if self.app.state.session_id != session_id:
            raise HTTPException(
                409, "Start this player's session before sending measurements."
            )

    def finish(self, session_id):
        with self.lock:
            settings = self.app.state.settings
            if settings is None:
                raise HTTPException(428, "Configure the player first.")
            saved = self.app.state.ai_store.session(
                settings.player.player_id, session_id
            )
            if saved and saved["status"] == "completed":
                return {
                    "session_id": session_id,
                    "status": "already_completed",
                    "mode": saved["mode"],
                }
            # Finishing needs persisted windows only, so the backend can also
            # finalize an interrupted session after this service restarts.
            if saved is None:
                self.require_active(session_id)
            was_active = self.app.state.session_id == session_id
            result = self.call(
                "POST",
                "/session/finish",
                CompletedSession(session_id=session_id, completed=True),
            )
            if was_active:
                self.last_window = self.last_result = None
            return result

    def restart(self, session_id, request):
        with self.lock:
            self.require_active(session_id)
            result = self.call(
                "POST",
                "/session/restart",
                RestartSession(
                    session_id=session_id, new_session_id=request.new_session_id
                ),
            )
            self.last_window = self.last_result = None
            return result

    def exertion(self, session_id):
        with self.lock:
            self.require_active(session_id)
            return self.call(
                "POST",
                "/session/exertion",
                CompletedSession(session_id=session_id, completed=True),
            )


def create_integration_app(
    data_dir: Path | None = None, public_model_path: Path | None = None
):
    """Use one worker per storage directory: live history belongs to this process."""
    root = (
        data_dir
        or Path(os.getenv("TACTICALTRACK_INTEGRATION_DATA_DIR", "data/integration"))
    ).resolve()
    _check_storage_boundary(root)
    public_path = public_model_path or Path(
        os.getenv("TACTICALTRACK_PUBLIC_MODEL", "models/public-session-rpe-v2.joblib")
    )

    @asynccontextmanager
    async def lifespan(app):
        async with AsyncExitStack() as stack:
            # The owner validates/loads the optional public artifact once and
            # recovers durable jobs once. No demo store or classifier is enabled.
            owner = create_app(
                model_path=root / "disabled-classifier.joblib",
                personal_model_path=root / "disabled-legacy-personal.joblib",
                public_model_path=public_path,
                database_url=f"sqlite:///{root / 'training.sqlite3'}",
                personal_models_root=root / "models",
            )
            await stack.enter_async_context(owner.router.lifespan_context(owner))
            app.state.store = owner.state.ai_store
            app.state.learner = owner.state.learner
            contexts = {}
            context_lock = asyncio.Lock()

            async def context(player_id):
                async with context_lock:
                    if player_id not in contexts:
                        # Hash IDs so filesystem paths never contain user input.
                        key = hashlib.sha256(player_id.encode()).hexdigest()
                        player_app = create_app(
                            model_path=root / "disabled-classifier.joblib",
                            personal_model_path=root
                            / "disabled-legacy-personal.joblib",
                            public_model_path=root
                            / "shared-public-loaded-by-owner.joblib",
                            settings_path=root / "players" / f"{key}.json",
                            shared_learning=(owner.state.ai_store, owner.state.learner),
                        )
                        await stack.enter_async_context(
                            player_app.router.lifespan_context(player_app)
                        )
                        contexts[player_id] = PlayerContext(player_app)
                    return contexts[player_id]

            app.state.context = context
            yield

    app = FastAPI(
        title="TacticalTrack AI — Backend Integration",
        version="1.0.0",
        lifespan=lifespan,
    )
    # Reuse storage error handling as well as analysis; keep error semantics equal.
    template = create_app()
    app.exception_handlers.update(template.exception_handlers)

    @app.get("/health/live", tags=["Health"])
    def live():
        return {"status": "alive", "service": "ai-integration", "api_version": "1"}

    @app.get("/health/ready", tags=["Health"])
    def ready():
        with app.state.store.engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return {"status": "ready", "model_required_to_collect_data": False}

    @app.get("/v1/players/{player_id}/settings", tags=["Players"])
    async def settings(player_id: PlayerID):
        ctx = await app.state.context(player_id)
        return await run_in_threadpool(ctx.call, "GET", "/settings")

    @app.put("/v1/players/{player_id}/settings", tags=["Players"])
    async def configure(player_id: PlayerID, settings: Settings):
        ctx = await app.state.context(player_id)
        return await run_in_threadpool(ctx.configure, player_id, settings)

    @app.post("/v1/players/{player_id}/sessions", tags=["Sessions"])
    async def start(player_id: PlayerID, request: SessionRequest):
        ctx = await app.state.context(player_id)
        return await run_in_threadpool(ctx.start, request)

    @app.post(
        "/v1/players/{player_id}/sessions/{session_id}/windows", tags=["Analysis"]
    )
    async def analyze(
        player_id: PlayerID, session_id: SessionID, request: SensorWindow
    ):
        ctx = await app.state.context(player_id)
        return await run_in_threadpool(ctx.analyze, player_id, session_id, request)

    @app.post(
        "/v1/players/{player_id}/sessions/{session_id}/reports", tags=["Learning"]
    )
    async def report(
        player_id: PlayerID, session_id: SessionID, request: FatigueReport
    ):
        ctx = await app.state.context(player_id)
        return await run_in_threadpool(
            ctx.call,
            "POST",
            "/reports",
            PlayerReport(
                player_id=player_id, session_id=session_id, **request.model_dump()
            ),
        )

    @app.post("/v1/players/{player_id}/sessions/{session_id}/finish", tags=["Sessions"])
    async def finish(player_id: PlayerID, session_id: SessionID):
        ctx = await app.state.context(player_id)
        return await run_in_threadpool(ctx.finish, session_id)

    @app.post(
        "/v1/players/{player_id}/sessions/{session_id}/restart", tags=["Sessions"]
    )
    async def restart(player_id: PlayerID, session_id: SessionID, request: NewSession):
        ctx = await app.state.context(player_id)
        return await run_in_threadpool(ctx.restart, session_id, request)

    @app.post(
        "/v1/players/{player_id}/sessions/{session_id}/exertion", tags=["Analysis"]
    )
    async def exertion(player_id: PlayerID, session_id: SessionID):
        ctx = await app.state.context(player_id)
        return await run_in_threadpool(ctx.exertion, session_id)

    @app.get("/v1/players/{player_id}/learning", tags=["Learning"])
    async def learning(player_id: PlayerID):
        return await run_in_threadpool(app.state.store.status, player_id)

    @app.get("/v1/players/{player_id}/history", tags=["Learning"])
    async def history(player_id: PlayerID):
        return await run_in_threadpool(app.state.store.history, player_id)

    @app.post("/v1/players/{player_id}/retrain", tags=["Learning"])
    async def retrain(player_id: PlayerID):
        ctx = await app.state.context(player_id)
        return await run_in_threadpool(
            ctx.call, "POST", "/ai/players/{player_id}/retrain", player_id
        )

    @app.get("/v1/training-jobs/{job_id}", tags=["Learning"])
    async def job(job_id: str):
        result = await run_in_threadpool(app.state.store.job, job_id)
        if result is None:
            raise HTTPException(404, "Unknown AI training job.")
        return result

    return app


app = create_integration_app()
