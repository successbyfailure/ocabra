import uuid
from datetime import datetime

import sqlalchemy as sa
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from ocabra.database import Base


class RequestStat(Base):
    __tablename__ = "request_stats"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    backend_type: Mapped[str | None] = mapped_column(String(64), index=True)
    request_kind: Mapped[str | None] = mapped_column(String(64), index=True)
    endpoint_path: Mapped[str | None] = mapped_column(String(256))
    status_code: Mapped[int | None] = mapped_column(Integer)
    gpu_index: Mapped[int | None] = mapped_column(Integer)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    # Pure generation time (ms) reported by the backend engine itself —
    # llama.cpp's ``timings.predicted_ms`` or Ollama's ``eval_duration``
    # (ns, converted). NULL when the backend doesn't report it (vLLM) or
    # for rows written before this field existed. ``duration_ms`` is wall
    # clock from the moment the HTTP request arrived — it includes queue
    # wait and cold-start time, so tok/s computed against it understates
    # real throughput under contention. Use this field for tok/s instead
    # when it's present. Added 2026-10-27 after a user's real tok/s came
    # out ~5 during a congested window despite the engine doing 50-80+ in
    # isolation — see gpu-bench/README.md.
    generation_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # llama.cpp self-speculative decoding (--spec-type draft-mtp and
    # friends) stats, straight from timings.draft_n / timings.draft_n_accepted
    # in the engine's own response. NULL for non-speculative loads and for
    # backends that don't report it (everything except llama.cpp). The
    # acceptance ratio (draft_n_accepted / draft_n) is the single number
    # that explains most of a self-MTP model's real-world tok/s — when it
    # drops, generation slows roughly proportionally. Added 2026-10-29 after
    # being unable to confirm live whether qwen3.8:27b's self-MTP acceptance
    # had regressed from an earlier ~80 tok/s baseline to ~33-35 tok/s —
    # with nothing persisted, the only way to check was catching a perfectly
    # uncontended moment to test live, which the same day's GPU1 contention
    # made impossible. See gpu-bench/README.md.
    draft_n: Mapped[int | None] = mapped_column(Integer, nullable=True)
    draft_n_accepted: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Pure decode/prompt-eval speed (tokens/sec) as computed by the engine
    # itself (timings.predicted_per_second / timings.prompt_per_second) —
    # independent of queueing/contention, unlike output_tokens/duration_ms.
    # prompt_per_second in particular is the only direct signal that a long
    # "no output yet" stretch is genuine large-prompt processing rather than
    # a hang (see the live-progress phase work in model_manager.py).
    predicted_tokens_per_second: Mapped[float | None] = mapped_column(Float, nullable=True)
    prompt_tokens_per_second: Mapped[float | None] = mapped_column(Float, nullable=True)
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    # Subset of ``input_tokens`` that hit the backend's prompt cache
    # (``usage.prompt_tokens_details.cached_tokens`` in the OpenAI schema).
    # NULL = backend didn't report it; 0 = reported, no cache hit.
    cached_tokens: Mapped[int | None] = mapped_column(Integer)
    # Subset of ``output_tokens`` the backend spent on hidden reasoning
    # (``usage.completion_tokens_details.reasoning_tokens``). When the
    # backend doesn't emit the detail we fall back to counting words of
    # ``choices[].message.reasoning_content`` and record the approximation.
    reasoning_tokens: Mapped[int | None] = mapped_column(Integer)
    # Vatios-hora estimados consumidos durante el request
    energy_wh: Mapped[float | None] = mapped_column(Float)
    error: Mapped[str | None] = mapped_column(Text)
    # Authenticated user who made the request; NULL for anonymous callers.
    # Index and FK as migration 0007 created them (INF-12): undeclared, an
    # autogenerate proposed dropping both.
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.Uuid,
        ForeignKey("users.id", ondelete="SET NULL", name="fk_request_stats_user_id"),
        nullable=True,
        index=True,
    )
    # Group associated with the API key used for this request; preserved even if group is deleted.
    group_id: Mapped[uuid.UUID | None] = mapped_column(sa.Uuid, nullable=True, index=True)
    # Name/label of the API key used; stored denormalized so it survives key deletion.
    api_key_name: Mapped[str | None] = mapped_column(String(256), nullable=True)
    # Client IP (real client behind Caddy via X-Forwarded-For) and user-agent —
    # let anonymous (keyless) requests be traced back to their source.
    client_addr: Mapped[str | None] = mapped_column(String(64), nullable=True)
    user_agent: Mapped[str | None] = mapped_column(String(512), nullable=True)
    # Node ID of the remote peer when the request was proxied via federation.
    remote_node_id: Mapped[str | None] = mapped_column(String(256), nullable=True)
    # Its name at the time (kept after the peer is deleted).
    remote_node_name: Mapped[str | None] = mapped_column(String(256), nullable=True)
    # Name of the peer that sent us this request (served here for another node).
    federation_inbound_from: Mapped[str | None] = mapped_column(String(256), nullable=True)
    # Why it went where it did: the federation decision reason, ``forced`` /
    # ``forced_local`` (X-Ocabra-Node), or ``fallback_local`` (peer failed).
    federation_route: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # Agent that originated this request (NULL for non-agent traffic).
    # Set on both the root request and every intermediate hop.
    agent_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("agents.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    # When this stat is an intermediate tool-loop hop, points at the root request_stat.
    # Root requests have ``parent_request_id = NULL`` and ``agent_id`` populated.
    parent_request_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("request_stats.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    # Bloque 20 — Duration estimator + router.
    # Per-family work descriptor used by the estimator to fit per-model
    # regressions (e.g. ``{"audio_seconds": 42.7}`` for whisper). Chat/
    # completion families can leave this NULL since input/output tokens
    # are already columns of their own.
    work_size_meta: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    # Runtime admission/load timing captured around the worker dispatch.
    # Kept as JSONB because llama.cpp can add slot/phase fields without a
    # schema migration for every new engine signal. Contracted keys live in
    # docs/CONTRACTS.md.
    runtime_telemetry: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    # When a router profile redirected this request to a different target,
    # this records the router's profile_id. NULL means the request went
    # directly to ``model_id`` without going through a router.
    via_router_profile_id: Mapped[str | None] = mapped_column(
        String(512), nullable=True, index=True
    )
    # Name the client sent (profile, alias, router target...). ``model_id`` is
    # the logical model key and ``backend_type`` the backend that served it.
    requested_model: Mapped[str | None] = mapped_column(String(512), nullable=True)
    runtime_preset: Mapped[str | None] = mapped_column(
        String(64), nullable=True, index=True
    )
    runtime_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    effective_context: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # True when this request was dispatched by BatchProcessor (identified via
    # the X-Internal-Request-Origin: batch header, see
    # ocabra.api.openai._deps.is_batch_origin_request) rather than a direct
    # client call — lets stats distinguish batch vs interactive load.
    is_batch: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)

    __table_args__ = (
        # Federation traffic only (migration 0043).
        Index(
            "ix_request_stats_federation",
            "started_at",
            postgresql_where=sa.text(
                "remote_node_id IS NOT NULL OR federation_inbound_from IS NOT NULL"
            ),
        ),
        # Stats aggregations that filter by model and time window (migration
        # 0054, REF-12): get_performance_stats, get_overview_stats and
        # get_request_stats with a model_id.
        Index("ix_request_stats_model_started", "model_id", "started_at"),
    )


class GpuStat(Base):
    __tablename__ = "gpu_stats"

    # Serie temporal agregada por minuto
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, primary_key=True
    )
    gpu_index: Mapped[int] = mapped_column(Integer, nullable=False, primary_key=True)
    utilization_pct: Mapped[float | None] = mapped_column(Float)
    vram_used_mb: Mapped[int | None] = mapped_column(Integer)
    power_draw_w: Mapped[float | None] = mapped_column(Float)
    temperature_c: Mapped[float | None] = mapped_column(Float)

    __table_args__ = (Index("ix_gpu_stats_recorded_at_gpu", "recorded_at", "gpu_index"),)


class ModelLoadStat(Base):
    __tablename__ = "model_load_stats"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    backend_type: Mapped[str | None] = mapped_column(String(64), index=True)
    # No index of its own: ix_model_load_stats_started_at_model leads with it.
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    gpu_count: Mapped[int | None] = mapped_column(Integer)
    gpu_indices: Mapped[str | None] = mapped_column(Text)
    # 0071: «ok» or «failed» (with ``error``); size of the weights loaded,
    # bytes the worker read from disk while loading (page-cache hits excluded),
    # VRAM it took and what triggered it (request / background / system).
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="ok", server_default="ok")
    error: Mapped[str | None] = mapped_column(Text)
    weights_bytes: Mapped[int | None] = mapped_column(sa.BigInteger)
    disk_read_bytes: Mapped[int | None] = mapped_column(sa.BigInteger)
    vram_mb: Mapped[int | None] = mapped_column(Integer)
    trigger: Mapped[str | None] = mapped_column(String(32))

    __table_args__ = (Index("ix_model_load_stats_started_at_model", "started_at", "model_id"),)


class ModelUnloadStat(Base):
    """One row per model unload: why, for whom, how long it stayed and how
    much it served (0071)."""

    __tablename__ = "model_unload_stats"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[str] = mapped_column(String(512), nullable=False)
    backend_type: Mapped[str | None] = mapped_column(String(64))
    unloaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    loaded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    residency_s: Mapped[float | None] = mapped_column(Float)
    requests_served: Mapped[int | None] = mapped_column(Integer)
    # vram_pressure, pressure, idle, background_make_room, vision_release,
    # manual, busy_timeout, runtime_context_switch…
    reason: Mapped[str] = mapped_column(String(64), nullable=False)
    # The model whose load made room by evicting this one, when known.
    evicted_for: Mapped[str | None] = mapped_column(String(512))
    gpu_indices: Mapped[str | None] = mapped_column(Text)
    vram_mb: Mapped[int | None] = mapped_column(Integer)

    __table_args__ = (
        Index("ix_model_unload_stats_unloaded_at_model", "unloaded_at", "model_id"),
    )


class ServiceGenerationStat(Base):
    """One row per completed (or force-evicted) generation job on an interactive service."""

    __tablename__ = "service_generation_stats"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    # Indexed under the ix_svc_gen_stats_* names (see __table_args__).
    service_id: Mapped[str] = mapped_column(String(64), nullable=False)
    service_type: Mapped[str | None] = mapped_column(String(64))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    gpu_index: Mapped[int | None] = mapped_column(Integer)
    vram_peak_mb: Mapped[int | None] = mapped_column(Integer)
    # True when the generation was interrupted by a forced eviction (grace period expired)
    evicted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    __table_args__ = (
        Index("ix_svc_gen_stats_service_id", "service_id"),
        Index("ix_svc_gen_stats_service_type", "service_type"),
        Index("ix_svc_gen_stats_started_at", "started_at"),
        Index("ix_svc_gen_stats_started_at_svc", "started_at", "service_id"),
    )


class ServerStat(Base):
    __tablename__ = "server_stats"

    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, primary_key=True
    )
    cpu_power_w: Mapped[float | None] = mapped_column(Float)
    cpu_temp_c: Mapped[float | None] = mapped_column(Float)
    total_gpu_power_w: Mapped[float | None] = mapped_column(Float)
    total_power_w: Mapped[float | None] = mapped_column(Float)

    __table_args__ = (Index("ix_server_stats_recorded_at", "recorded_at"),)


class ToolCallStat(Base):
    """One row per MCP tool_call executed inside an agent tool-loop.

    Linked to the root ``request_stats`` row via ``request_stat_id`` when
    available (the root is the entry point created by the StatsMiddleware for
    the HTTP request that invoked the agent).  ``tool_args_redacted`` must
    already have secrets redacted by the AgentExecutor — we never persist raw
    args.  ``result_summary`` is truncated to ``mcp_result_max_bytes`` (text).
    """

    __tablename__ = "tool_call_stats"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    request_stat_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("request_stats.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    agent_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("agents.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    mcp_server_alias: Mapped[str] = mapped_column(String(128), nullable=False)
    tool_name: Mapped[str] = mapped_column(String(256), nullable=False)
    tool_args_redacted: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    result_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="ok")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    hop_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )

    __table_args__ = (
        Index(
            "ix_tool_call_stats_alias_tool",
            "mcp_server_alias",
            "tool_name",
        ),
    )
