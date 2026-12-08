"""Palabras de activación (microWakeWord → ESPHome) entrenadas desde oCabra.

Ver ``docs/tasks/wakeword-training-plan.md``. Módulo hermano de los
entrenamientos LoRA (``db/training.py``): los ficheros viven en
``settings.training_data_dir/wakeword`` (``samples/<id>/*.wav`` y
``jobs/<id>/``); aquí solo el estado, la configuración y lo que informa el
entrenador.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from ocabra.database import Base


class WakewordSampleSet(Base):
    """Un conjunto reutilizable de grabaciones del usuario (WAV 16 kHz mono)."""

    __tablename__ = "wakeword_sample_sets"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    # positive (dicen la palabra) | ambient (audio de la casa sin la palabra)
    kind: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    language: Mapped[str | None] = mapped_column(Text, nullable=True)
    # La frase que dicen (solo en los positivos).
    phrase: Mapped[str | None] = mapped_column(Text, nullable=True)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    # Nombres que da el usuario al grabar (para separar locutores al evaluar).
    speakers: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)
    created_by: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class WakewordJob(Base):
    """Un entrenamiento de palabra de activación (preparar en CPU + entrenar en GPU)."""

    __tablename__ = "wakeword_jobs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    wake_word: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str] = mapped_column(Text, nullable=False)
    # Fuentes, negativos, filtro STT y pasos (ver «config de un trabajo» del plan).
    config: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    gpu: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Trabajo del que sale (``iterate``).
    parent_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("wakeword_jobs.id", ondelete="SET NULL"), nullable=True
    )
    # queued | preparing | training | completed | failed | cancelled
    status: Mapped[str] = mapped_column(Text, nullable=False, default="queued", index=True)
    # assets | generating | clones | filtering | features | training | exporting | evaluating
    phase: Mapped[str | None] = mapped_column(Text, nullable=True)
    progress: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True), nullable=True)
    curve: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True), nullable=True)
    # report.json del entrenador: umbral, FA/h, rechazos, roc, por fuente.
    report: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True), nullable=True)
    # {"slug", "tflite", "json", "tflite_kb"}
    artifacts: Mapped[dict | None] = mapped_column(JSONB(none_as_null=True), nullable=True)
    # Token de la URL pública para ESPHome (sin auth: el token la hace no adivinable).
    public_token: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class WakewordDevice(Base):
    """Una placa ESP con el firmware grabadora de oCabra (graba muestras con su micrófono).

    Se conecta sola a oCabra por WebSocket con ``token`` (aquí solo su hash);
    oCabra lo genera al instalar el firmware desde el navegador y lo graba en
    la partición NVS junto al WiFi. Es de quien la instaló: solo él (o un
    administrador) puede hacerla grabar.
    """

    __tablename__ = "wakeword_devices"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    # esp32-s3-box-3 | atom-echo | waveshare-s3-audio | esp32-inmp441 | esp32s3-inmp441
    board: Mapped[str] = mapped_column(Text, nullable=False)
    token_hash: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    # Lo que la placa dice al conectarse (hello).
    mac: Mapped[str | None] = mapped_column(Text, nullable=True)
    firmware: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[uuid.UUID | None] = mapped_column(UUID(as_uuid=True), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
