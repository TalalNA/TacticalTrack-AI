"""AI-owned persistence. SQLite locally; SQL Server through a configured URL."""

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from sqlalchemy import (
    BigInteger,
    Column,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    func,
    select,
    update,
)
from sqlalchemy.exc import IntegrityError

from tacticaltrack.coaching import TrackSample
from tacticaltrack.hardware import (
    HARDWARE_FEATURE_VERSION,
    PERSONAL_WORKLOAD_FEATURES,
    personal_workload_features,
)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


class StoreConflict(ValueError):
    pass


class AIStore:
    def __init__(self, url, *, data_origin="measured"):
        if data_origin not in {"measured", "demonstration"}:
            raise ValueError("Unknown AI database origin.")
        self.data_origin = data_origin
        self.engine = create_engine(url, pool_pre_ping=True)
        if self.engine.dialect.name == "sqlite":

            @event.listens_for(self.engine, "connect")
            def configure(connection, _):
                connection.execute("PRAGMA foreign_keys=ON")
                connection.execute("PRAGMA busy_timeout=10000")
                connection.execute("PRAGMA journal_mode=WAL")

        metadata = MetaData()
        self.context = Table(
            "ai_context",
            metadata,
            Column("id", String(16), primary_key=True),
            Column("data_origin", String(24), nullable=False),
        )
        self.sessions = Table(
            "ai_sessions",
            metadata,
            Column("id", String(36), primary_key=True),
            Column("player_id", String(64), nullable=False, index=True),
            Column("session_id", String(64), nullable=False),
            Column("mode", String(16), nullable=False),
            Column("status", String(16), nullable=False),
            Column("profile_json", Text, nullable=False),
            Column("created_at", String(40), nullable=False),
            Column("completed_at", String(40)),
            UniqueConstraint("player_id", "session_id", name="uq_ai_player_session"),
        )
        self.windows = Table(
            "ai_windows",
            metadata,
            Column("id", String(36), primary_key=True),
            Column(
                "session_fk",
                String(36),
                ForeignKey("ai_sessions.id"),
                nullable=False,
                index=True,
            ),
            Column("end_us", BigInteger, nullable=False),
            Column("timestamp_s", Float, nullable=False),
            Column("feature_version", Integer, nullable=False),
            Column("features_json", Text, nullable=False),
            Column("samples_json", Text, nullable=False),
            Column("predicted_fatigue", Float),
            Column("model_version", String(36)),
            Column("reported_fatigue", Float),
            Column("reported_at", String(40)),
            Column("created_at", String(40), nullable=False),
            UniqueConstraint("session_fk", "end_us", name="uq_ai_session_window"),
        )
        self.models = Table(
            "ai_models",
            metadata,
            Column("version", String(36), primary_key=True),
            Column("player_id", String(64), nullable=False, index=True),
            Column("status", String(16), nullable=False),
            Column("artifact_path", Text),
            Column("dataset_hash", String(64), nullable=False),
            Column("metadata_json", Text, nullable=False),
            Column("created_at", String(40), nullable=False),
        )
        self.jobs = Table(
            "ai_training_jobs",
            metadata,
            Column("id", String(36), primary_key=True),
            Column("player_id", String(64), nullable=False, index=True),
            Column("status", String(24), nullable=False),
            Column("result_json", Text),
            Column("created_at", String(40), nullable=False),
            Column("finished_at", String(40)),
        )
        if self.engine.dialect.name == "sqlite":
            database = self.engine.url.database
            if database and database != ":memory:":
                Path(database).parent.mkdir(parents=True, exist_ok=True)
        metadata.create_all(self.engine)
        with self.engine.begin() as connection:
            bound = connection.execute(
                select(self.context.c.data_origin).where(self.context.c.id == "origin")
            ).scalar()
            if bound is not None and bound != data_origin:
                raise ValueError(
                    "Demonstration and measured data must use separate AI databases."
                )
            if bound is None:
                if (
                    data_origin == "demonstration"
                    and connection.execute(
                        select(func.count()).select_from(self.sessions)
                    ).scalar()
                ):
                    raise ValueError(
                        "An existing populated AI database cannot be relabeled as a demonstration."
                    )
                connection.execute(
                    self.context.insert().values(id="origin", data_origin=data_origin)
                )

    def session(self, player_id, session_id):
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    select(self.sessions).where(
                        self.sessions.c.player_id == player_id,
                        self.sessions.c.session_id == session_id,
                    )
                )
                .mappings()
                .first()
            )
            return dict(row) if row else None

    def record_window(
        self,
        *,
        player_id,
        session_id,
        mode,
        profile,
        timestamp_s,
        features,
        samples,
        prediction=None,
        model_version=None,
    ):
        if mode not in {"training", "inference"}:
            raise ValueError("AI session mode must be training or inference.")
        if (
            not math.isfinite(timestamp_s)
            or not 0 <= timestamp_s < (2**63 - 1) / 1_000_000
        ):
            raise ValueError(
                "Window timestamp must be finite, nonnegative and representable in microseconds."
            )
        if prediction is not None and (
            not math.isfinite(prediction) or not 0 <= prediction <= 10
        ):
            raise ValueError("Stored predictions must be finite and between 0 and 10.")
        reserved = {
            "player_id",
            "session_id",
            "window_id",
            "source",
            "fatigue_0_10",
            "session_started_at",
            "session_completed_at",
            "label_available_at",
            "sample_end_timestamp_s",
            "session_rpe_0_10",
        }
        if reserved.intersection(features):
            raise ValueError(
                "Sensor features cannot contain labels, IDs or evaluation timestamps."
            )
        end_us = round(timestamp_s * 1_000_000)
        values = encode(features)
        raw_samples = encode(samples)
        try:
            with self.engine.begin() as connection:
                session = (
                    connection.execute(
                        select(self.sessions).where(
                            self.sessions.c.player_id == player_id,
                            self.sessions.c.session_id == session_id,
                        )
                    )
                    .mappings()
                    .first()
                )
                if session is None:
                    session = {
                        "id": str(uuid4()),
                        "mode": mode,
                        "status": "active",
                        "player_id": player_id,
                        "session_id": session_id,
                        "profile_json": encode(profile),
                        "created_at": utc_now(),
                    }
                    connection.execute(self.sessions.insert().values(**session))
                if session["status"] != "active":
                    raise StoreConflict(
                        "This saved session is completed; use a new session ID."
                    )
                if session["mode"] != mode or session["profile_json"] != encode(
                    profile
                ):
                    raise StoreConflict(
                        "Session mode/profile differs from the saved session; use a new ID."
                    )
                existing = (
                    connection.execute(
                        select(self.windows).where(
                            self.windows.c.session_fk == session["id"],
                            self.windows.c.end_us == end_us,
                        )
                    )
                    .mappings()
                    .first()
                )
                if existing:
                    if (
                        existing["features_json"] != values
                        or existing["samples_json"] != raw_samples
                    ):
                        raise StoreConflict(
                            "A saved window cannot be overwritten with different sensor values."
                        )
                    return existing["id"]
                identifier = str(uuid4())
                connection.execute(
                    self.windows.insert().values(
                        id=identifier,
                        session_fk=session["id"],
                        end_us=end_us,
                        timestamp_s=timestamp_s,
                        feature_version=HARDWARE_FEATURE_VERSION,
                        features_json=values,
                        samples_json=raw_samples,
                        predicted_fatigue=prediction,
                        model_version=model_version,
                        created_at=utc_now(),
                    )
                )
                return identifier
        except IntegrityError as error:
            raise StoreConflict(
                "This session/window was saved concurrently; retry the request."
            ) from error

    def label_window(self, player_id, session_id, timestamp_s, fatigue):
        if not 0 <= fatigue <= 10:
            raise ValueError("Fatigue report must be between 0 and 10.")
        if not math.isfinite(timestamp_s) or timestamp_s < 0:
            raise ValueError("Report timestamp must be finite and nonnegative.")
        with self.engine.begin() as connection:
            session = (
                connection.execute(
                    select(self.sessions).where(
                        self.sessions.c.player_id == player_id,
                        self.sessions.c.session_id == session_id,
                    )
                )
                .mappings()
                .first()
            )
            if not session:
                raise StoreConflict(
                    "No measured session exists for this player/session ID."
                )
            if session["mode"] != "training":
                raise StoreConflict(
                    "Inference sessions do not supply training labels; use training mode for collection."
                )
            window = (
                connection.execute(
                    select(self.windows).where(
                        self.windows.c.session_fk == session["id"],
                        self.windows.c.end_us == round(timestamp_s * 1_000_000),
                    )
                )
                .mappings()
                .first()
            )
            if not window:
                raise StoreConflict(
                    "No saved measured window matches the report timestamp."
                )
            changed = connection.execute(
                update(self.windows)
                .where(
                    self.windows.c.id == window["id"],
                    self.windows.c.reported_fatigue.is_(None),
                )
                .values(reported_fatigue=fatigue, reported_at=utc_now())
            )
            if changed.rowcount != 1:
                raise StoreConflict("This window already has a player report.")
            return {
                "window_id": window["id"],
                "session_completed": session["status"] == "completed",
            }

    def complete_session(self, player_id, session_id):
        with self.engine.begin() as connection:
            row = (
                connection.execute(
                    select(self.sessions).where(
                        self.sessions.c.player_id == player_id,
                        self.sessions.c.session_id == session_id,
                    )
                )
                .mappings()
                .first()
            )
            if not row:
                raise StoreConflict(
                    "No measured windows have been saved for this session."
                )
            if row["status"] == "abandoned":
                raise StoreConflict(
                    "A restarted/abandoned session is excluded from training and cannot be completed."
                )
            if row["status"] != "completed":
                connection.execute(
                    update(self.sessions)
                    .where(self.sessions.c.id == row["id"])
                    .values(status="completed", completed_at=utc_now())
                )
            return row["mode"]

    def abandon_training_session(self, player_id, session_id):
        """Retain unfinished records for audit, without using them for learning."""
        with self.engine.begin() as connection:
            row = (
                connection.execute(
                    select(self.sessions).where(
                        self.sessions.c.player_id == player_id,
                        self.sessions.c.session_id == session_id,
                    )
                )
                .mappings()
                .first()
            )
            if not row:
                return "empty"
            if row["mode"] != "training":
                raise StoreConflict(
                    "Only a training session can be restarted here; finish the game first."
                )
            if row["status"] == "completed":
                raise StoreConflict(
                    "Completed training is preserved. Start a new session instead."
                )
            connection.execute(
                update(self.sessions)
                .where(self.sessions.c.id == row["id"])
                .values(status="abandoned", completed_at=utc_now())
            )
            return "abandoned"

    def training_snapshot(self, player_id=None, *, before=None, exclude_player_id=None):
        """Completed, genuinely labeled records, optionally as known at a cutoff.

        A shared learner must not borrow another player's future session or a
        historical measurement whose answer was only supplied after the cutoff.
        """
        s, w = self.sessions.c, self.windows.c
        conditions = [
            s.mode == "training",
            s.status == "completed",
            w.reported_fatigue.is_not(None),
            w.feature_version == HARDWARE_FEATURE_VERSION,
        ]
        if player_id is not None:
            conditions.append(s.player_id == player_id)
        if exclude_player_id is not None:
            conditions.append(s.player_id != exclude_player_id)
        if before is not None:
            conditions.extend([s.completed_at < before, w.reported_at < before])
        with self.engine.connect() as connection:
            rows = (
                connection.execute(
                    select(
                        w.id,
                        w.timestamp_s,
                        w.features_json,
                        w.reported_fatigue,
                        w.reported_at,
                        w.predicted_fatigue,
                        w.model_version,
                        s.player_id,
                        s.session_id,
                        s.created_at,
                        s.completed_at,
                    )
                    .select_from(self.windows.join(self.sessions, w.session_fk == s.id))
                    .where(*conditions)
                    .order_by(s.created_at, s.id, w.timestamp_s)
                )
                .mappings()
                .all()
            )
        records = [
            {
                # Older/corrupt feature JSON must never override authoritative
                # identity, true labels or the as-of evaluation timestamps.
                **json.loads(r["features_json"]),
                "window_id": r["id"],
                "player_id": r["player_id"],
                "session_id": r["session_id"],
                "session_started_at": r["created_at"],
                "session_completed_at": r["completed_at"],
                "label_available_at": r["reported_at"],
                "sample_end_timestamp_s": r["timestamp_s"],
                "source": "sensor"
                if self.data_origin == "measured"
                else "demonstration",
                "fatigue_0_10": r["reported_fatigue"],
                "pre_feedback_prediction": r["predicted_fatigue"],
                "pre_feedback_model_version": r["model_version"],
            }
            for r in rows
        ]
        # Derive new personal inputs from immutable OLD raw windows when they
        # are actually available. Do not rewrite records, labels or old models.
        # New rows already carry these inputs, so avoid loading their raw JSON.
        missing = {
            r["window_id"]: r
            for r in records
            if any(r.get(name) is None for name in PERSONAL_WORKLOAD_FEATURES)
        }
        if missing:
            identifiers = list(missing)
            with self.engine.connect() as connection:
                # Stay below SQLite/SQL Server parameter limits for old stores.
                for start in range(0, len(identifiers), 500):
                    raw_rows = connection.execute(
                        select(w.id, w.samples_json).where(
                            w.id.in_(identifiers[start : start + 500])
                        )
                    ).mappings()
                    for row in raw_rows:
                        try:
                            raw = json.loads(row["samples_json"])
                            if not isinstance(raw, list):
                                continue
                            points = [TrackSample.model_validate(p) for p in raw]
                            derived = personal_workload_features(points)
                        except (TypeError, ValueError):
                            # Missing/old sensor formats are unavailable, not
                            # fabricated zero distance or zero sprint seconds.
                            continue
                        record = missing[row["id"]]
                        for name, value in derived.items():
                            if record.get(name) is None:
                                record[name] = value
        fingerprint = hashlib.sha256(encode(records).encode()).hexdigest()
        return records, fingerprint

    def active_model(self, player_id):
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    select(self.models)
                    .where(
                        self.models.c.player_id == player_id,
                        self.models.c.status == "active",
                    )
                    .order_by(self.models.c.created_at.desc())
                )
                .mappings()
                .first()
            )
            return (
                {**dict(row), "metadata": json.loads(row["metadata_json"])}
                if row
                else None
            )

    def save_model(
        self, *, player_id, version, status, artifact_path, dataset_hash, metadata
    ):
        if metadata.get("data_origin", "measured") != self.data_origin:
            raise ValueError(
                "A demonstration model cannot be registered as a measured-player model."
            )
        with self.engine.begin() as connection:
            if status == "active":
                connection.execute(
                    update(self.models)
                    .where(
                        self.models.c.player_id == player_id,
                        self.models.c.status == "active",
                    )
                    .values(status="archived")
                )
            connection.execute(
                self.models.insert().values(
                    version=version,
                    player_id=player_id,
                    status=status,
                    artifact_path=str(artifact_path) if artifact_path else None,
                    dataset_hash=dataset_hash,
                    metadata_json=encode(metadata),
                    created_at=utc_now(),
                )
            )

    def previous_rejection(self, player_id, dataset_hash):
        with self.engine.connect() as connection:
            return connection.execute(
                select(self.models.c.version)
                .where(
                    self.models.c.player_id == player_id,
                    self.models.c.dataset_hash == dataset_hash,
                    self.models.c.status == "rejected",
                )
                .order_by(self.models.c.created_at.desc())
            ).scalar()

    def latest_evaluation(self, player_id):
        """Outer test sessions remain consumed even when a model is rejected."""
        with self.engine.connect() as connection:
            metadata = connection.execute(
                select(self.models.c.metadata_json)
                .where(self.models.c.player_id == player_id)
                .order_by(self.models.c.created_at.desc())
                .limit(1)
            ).scalar()
        return json.loads(metadata) if metadata else None

    def queue_job(self, player_id):
        with self.engine.begin() as connection:
            existing = connection.execute(
                select(self.jobs.c.id).where(
                    self.jobs.c.player_id == player_id, self.jobs.c.status == "queued"
                )
            ).scalar()
            if existing:
                return existing
            identifier = str(uuid4())
            connection.execute(
                self.jobs.insert().values(
                    id=identifier,
                    player_id=player_id,
                    status="queued",
                    created_at=utc_now(),
                )
            )
            return identifier

    def claim_job(self, identifier):
        with self.engine.begin() as connection:
            return (
                connection.execute(
                    update(self.jobs)
                    .where(self.jobs.c.id == identifier, self.jobs.c.status == "queued")
                    .values(status="running")
                ).rowcount
                == 1
            )

    def finish_job(self, identifier, status, result):
        with self.engine.begin() as connection:
            connection.execute(
                update(self.jobs)
                .where(self.jobs.c.id == identifier)
                .values(
                    status=status, result_json=encode(result), finished_at=utc_now()
                )
            )

    def job(self, identifier):
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    select(self.jobs).where(self.jobs.c.id == identifier)
                )
                .mappings()
                .first()
            )
            return (
                {
                    **dict(row),
                    "result": json.loads(row["result_json"])
                    if row["result_json"]
                    else None,
                }
                if row
                else None
            )

    def recover_jobs(self):
        # Run once on startup of this single-worker AI service after a restart.
        with self.engine.begin() as connection:
            connection.execute(
                update(self.jobs)
                .where(self.jobs.c.status == "running")
                .values(status="queued")
            )
            return connection.execute(
                select(self.jobs.c.id, self.jobs.c.player_id).where(
                    self.jobs.c.status == "queued"
                )
            ).all()

    def status(self, player_id):
        with self.engine.connect() as connection:
            sessions = (
                connection.execute(
                    select(self.sessions).where(self.sessions.c.player_id == player_id)
                )
                .mappings()
                .all()
            )
            latest = connection.execute(
                select(self.jobs.c.id)
                .where(self.jobs.c.player_id == player_id)
                .order_by(self.jobs.c.created_at.desc())
            ).scalar()
            counts = connection.execute(
                select(
                    func.count(self.windows.c.id),
                    func.count(self.windows.c.reported_fatigue),
                )
                .select_from(
                    self.windows.join(
                        self.sessions, self.windows.c.session_fk == self.sessions.c.id
                    )
                )
                .where(self.sessions.c.player_id == player_id)
            ).one()
        records, _ = self.training_snapshot(player_id)
        active = self.active_model(player_id)
        return {
            "player_id": player_id,
            "data_origin": self.data_origin,
            "saved_sessions": len(sessions),
            "saved_windows": counts[0],
            "total_labeled_windows": counts[1],
            "completed_training_sessions": sum(
                s["status"] == "completed" and s["mode"] == "training" for s in sessions
            ),
            "eligible_labeled_windows": len(records),
            "active_model_version": active["version"] if active else None,
            "active_model_metadata": active["metadata"] if active else None,
            "latest_training_job": self.job(latest) if latest else None,
        }

    def history(self, player_id):
        with self.engine.connect() as connection:
            sessions = (
                connection.execute(
                    select(self.sessions)
                    .where(self.sessions.c.player_id == player_id)
                    .order_by(self.sessions.c.created_at.desc())
                    .limit(50)
                )
                .mappings()
                .all()
            )
            counts = connection.execute(
                select(
                    self.windows.c.session_fk,
                    func.count(self.windows.c.id),
                    func.count(self.windows.c.reported_fatigue),
                )
                .select_from(
                    self.windows.join(
                        self.sessions, self.windows.c.session_fk == self.sessions.c.id
                    )
                )
                .where(self.sessions.c.player_id == player_id)
                .group_by(self.windows.c.session_fk)
            ).all()
            totals = {r[0]: (r[1], r[2]) for r in counts}
            models = (
                connection.execute(
                    select(self.models)
                    .where(self.models.c.player_id == player_id)
                    .order_by(self.models.c.created_at.desc())
                    .limit(20)
                )
                .mappings()
                .all()
            )
            windows = (
                connection.execute(
                    select(self.windows, self.sessions.c.session_id)
                    .select_from(
                        self.windows.join(
                            self.sessions,
                            self.windows.c.session_fk == self.sessions.c.id,
                        )
                    )
                    .where(self.sessions.c.player_id == player_id)
                    .order_by(self.windows.c.created_at.desc())
                    .limit(20)
                )
                .mappings()
                .all()
            )
        return {
            "sessions": [
                {
                    "session_id": r["session_id"],
                    "mode": r["mode"],
                    "status": r["status"],
                    "created_at": r["created_at"],
                    "completed_at": r["completed_at"],
                    "windows": totals.get(r["id"], (0, 0))[0],
                    "labels": totals.get(r["id"], (0, 0))[1],
                }
                for r in sessions
            ],
            "models": [
                {
                    "version": r["version"],
                    "status": r["status"],
                    "created_at": r["created_at"],
                    "metadata": json.loads(r["metadata_json"]),
                }
                for r in models
            ],
            "windows": [
                {
                    "window_id": r["id"],
                    "session_id": r["session_id"],
                    "timestamp_s": r["timestamp_s"],
                    "reported_fatigue": r["reported_fatigue"],
                    "predicted_fatigue": r["predicted_fatigue"],
                    "model_version": r["model_version"],
                    "features": json.loads(r["features_json"]),
                }
                for r in windows
            ],
        }

    def close(self):
        self.engine.dispose()
