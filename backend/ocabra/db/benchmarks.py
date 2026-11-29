"""Persisted benchmark runs and their individual attempts."""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ocabra.database import Base


class BenchmarkProvider(Base):
    """A stored OpenAI-compatible endpoint and its encrypted credential."""

    __tablename__ = "benchmark_providers"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    chat_url: Mapped[str] = mapped_column(Text, nullable=False)
    api_key_encrypted: Mapped[str] = mapped_column(Text, nullable=False)


class BenchmarkRun(Base):
    __tablename__ = "benchmark_runs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    app: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    suite: Mapped[str] = mapped_column(Text, nullable=False)
    revision: Mapped[str | None] = mapped_column(Text, nullable=True)
    models: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    suite_args: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="queued", index=True)
    phase: Mapped[str] = mapped_column(Text, nullable=False, default="queued")
    schedule_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("benchmark_schedules.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    is_baseline: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    auto_pause: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    # Nodo de la federación donde se mide (nombre del peer); None = este nodo.
    # El runner sigue en el hub y sus peticiones van forzadas a ese nodo.
    node: Mapped[str | None] = mapped_column(Text, nullable=True)
    sampling: Mapped[str | None] = mapped_column(Text, nullable=True)
    provider_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), index=True)
    # Pod propio: especificación de la máquina (ver api BenchmarkCloudSpec).
    cloud: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True), nullable=True)
    cloud_request_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    cloud_node_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    # Ejecuciones pedidas juntas (batería): con pod propio comparten máquina.
    batch_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), nullable=True, index=True
    )
    pause_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    current_model_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    current_model: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    workspace_path: Mapped[str] = mapped_column(Text, nullable=False)
    result: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    contaminated_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    external_activity_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    attempts: Mapped[list[BenchmarkAttempt]] = relationship(
        "BenchmarkAttempt",
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="BenchmarkAttempt.started_at",
    )

    __table_args__ = (
        Index("ix_benchmark_runs_created_at", "created_at"),
        Index(
            "uq_benchmark_runs_baseline_suite",
            "app",
            "suite",
            unique=True,
            postgresql_where=text("is_baseline"),
        ),
    )


class BenchmarkAttempt(Base):
    __tablename__ = "benchmark_attempts"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("benchmark_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model: Mapped[str] = mapped_column(Text, nullable=False)
    attempt_number: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    workspace_path: Mapped[str] = mapped_column(Text, nullable=False)
    log_path: Mapped[str] = mapped_column(Text, nullable=False)
    return_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    result: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    environment: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    external_requests: Mapped[list[dict]] = mapped_column(JSONB, nullable=False, default=list)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    run: Mapped[BenchmarkRun] = relationship("BenchmarkRun", back_populates="attempts")

    __table_args__ = (
        Index("ix_benchmark_attempts_run_model", "run_id", "model"),
        Index(
            "uq_benchmark_attempts_run_number",
            "run_id",
            "model",
            "attempt_number",
            unique=True,
        ),
    )


class BenchmarkSchedule(Base):
    """Reusable benchmark template, optionally enabled on a weekly schedule."""

    __tablename__ = "benchmark_schedules"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    app: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    suite: Mapped[str] = mapped_column(Text, nullable=False)
    revision: Mapped[str | None] = mapped_column(Text, nullable=True)
    models: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    suite_args: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    auto_pause: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    node: Mapped[str | None] = mapped_column(Text, nullable=True)
    sampling: Mapped[str | None] = mapped_column(Text, nullable=True)
    provider_id: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), index=True)
    cloud: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True), nullable=True)
    # Más pruebas del plan: [{app, suite, suite_args}].
    battery: Mapped[list | None] = mapped_column(JSONB(none_as_null=True), nullable=True)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    weekdays: Mapped[list[int]] = mapped_column(JSONB, nullable=False, default=list)
    time_of_day: Mapped[str] = mapped_column(Text, nullable=False, default="02:00")
    timezone: Mapped[str] = mapped_column(Text, nullable=False, default="Europe/Madrid")
    next_run_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    last_run_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_run_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("benchmark_runs.id", ondelete="SET NULL"), nullable=True
    )
    created_by: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (Index("ix_benchmark_schedules_due", "enabled", "next_run_at"),)


class BenchmarkCapture(Base):
    """One request of the benchmark runner and its response, compressed.

    Only traffic with the benchmark service key (never a user's): the material
    to study failures and build fine-tuning data. Kept until deleted by hand.
    ``data`` is zlib-compressed JSON ``{"request": ..., "response": ...}``; a
    streamed response is kept as the raw SSE text.
    """

    __tablename__ = "benchmark_captures"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("benchmark_runs.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    attempt_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("benchmark_attempts.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    node: Mapped[str] = mapped_column(Text, nullable=False, default="")
    model: Mapped[str | None] = mapped_column(Text, nullable=True)
    path: Mapped[str] = mapped_column(Text, nullable=False)
    status_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    streamed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    raw_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    stored_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    data: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)


class BenchmarkArtifact(Base):
    """The files a suite wrote during one attempt (tar.gz).

    Its per-case outputs (IFEval responses, BFCL scores, Corrala and Fulcrum
    ``runs.jsonl``, reports) lived only in the attempt's workspace and were lost
    with it. Kept until deleted by hand.
    """

    __tablename__ = "benchmark_artifacts"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("benchmark_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    attempt_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("benchmark_attempts.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    files: Mapped[list[dict]] = mapped_column(JSONB, nullable=False, default=list)
    raw_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    stored_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    data: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
