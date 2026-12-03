"""Datasets y trabajos de entrenamiento (LoRA/QLoRA) gestionados desde oCabra.

Ver ``docs/tasks/training-plan.md``. Los ficheros viven en
``settings.training_data_dir`` (``datasets/<id>/`` y ``jobs/<id>/``); aquí
solo el estado, la receta, los parámetros y lo que informa el entrenador.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from ocabra.database import Base


class TrainingDataset(Base):
    __tablename__ = "training_datasets"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    # La receta de build_mix.py (fuentes, cuotas, eval, semilla).
    recipe: Mapped[dict] = mapped_column(JSONB, nullable=False)
    # draft | building | ready | failed | cancelled
    status: Mapped[str] = mapped_column(Text, nullable=False, default="draft", index=True)
    # Lo que escribe build_mix.py en stats.json (por fuente y categoría).
    stats: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True), nullable=True)
    progress: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True), nullable=True)
    train_examples: Mapped[int | None] = mapped_column(Integer, nullable=True)
    eval_examples: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    built_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class TrainingJob(Base):
    __tablename__ = "training_jobs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    dataset_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("training_datasets.id", ondelete="SET NULL"), nullable=True
    )
    # Repo de Hugging Face que se entrena (unsloth/gemma-4-12b-it…).
    base_model: Mapped[str] = mapped_column(Text, nullable=False)
    # Modelo de oCabra sobre el que se servirá el LoRA (llamacpp_mks/gemma4:12b).
    served_model_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    # job.json sin dataset ni rutas: lora, train, gguf, chat_template.
    params: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    # local | pod
    target: Mapped[str] = mapped_column(Text, nullable=False)
    # local: {"gpu": 1}; pod: {"gpu_type_id", "cloud", "disk_gb", "max_hours"}
    target_spec: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    # queued | launching | running | uploading | completed | failed | cancelled
    status: Mapped[str] = mapped_column(Text, nullable=False, default="queued", index=True)
    # loading | preparing | training | evaluating | saving | converting
    phase: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Último progreso: step, total_steps, loss, lr, epoch, vram_gib…
    progress: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True), nullable=True)
    # Serie de loss para la gráfica: [[step, loss], …] (y eval_loss aparte).
    curve: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True), nullable=True)
    report: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True), nullable=True)
    # Ficheros del resultado: {"gguf": "<ruta en models/loras>", "adapter": …}
    artifacts: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True), nullable=True)
    # Perfil de oCabra creado con el LoRA (si se pidió).
    profile_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    pod_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    cost_per_hr: Mapped[float | None] = mapped_column(Float, nullable=True)
    # sha256 del token con el que el pod habla con el hub.
    token_hash: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
