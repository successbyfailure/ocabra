"""Trabajos del Playground con resultado guardado (música, 3D, escalado).

Como en ``video_jobs``: la entrada (prompt, imagen, vídeo) no se guarda en la
base de datos, vive en memoria mientras el trabajo espera o corre. Lo que queda
en la fila es el estado, unos metadatos de la respuesta (cabeceras
``x-ocabra-*``, tiempos) y dónde está el resultado hasta que caduca.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import BigInteger, DateTime, ForeignKey, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from ocabra.database import Base


class MediaJob(Base):
    __tablename__ = "media_jobs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=True, index=True
    )
    # music | 3d | upscale_image | upscale_video
    kind: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    model: Mapped[str | None] = mapped_column(Text, nullable=True)
    # queued | in_progress | completed | failed | cancelled
    status: Mapped[str] = mapped_column(Text, nullable=False, default="queued", index=True)
    # Lo que el cliente quiere ver en el historial sin guardar la entrada:
    # nombre del fichero subido, duración pedida… (lo decide el frontend).
    label: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    mime: Mapped[str | None] = mapped_column(Text, nullable=True)
    storage_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    meta: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def to_dict(self, queue_position: int | None = None) -> dict[str, Any]:
        def ts(value: datetime | None) -> str | None:
            return value.isoformat() if value is not None else None

        return {
            "id": str(self.id),
            "kind": self.kind,
            "model": self.model,
            "status": self.status,
            "label": self.label,
            "error": self.error,
            "mime": self.mime,
            "bytes": self.bytes,
            "meta": self.meta or {},
            "queuePosition": queue_position,
            "createdAt": ts(self.created_at),
            "startedAt": ts(self.started_at),
            "completedAt": ts(self.completed_at),
            "expiresAt": ts(self.expires_at),
        }
