"""Registro de accesos: quién (usuario) y desde dónde (IP real) hizo qué.

Lo escriben el api (acciones del panel: logins, logouts y todo lo que cambia
algo bajo ``/ocabra/*``) y el gateway de los servicios interactivos (ComfyUI,
A1111…: páginas abiertas, acciones, WebSockets, arranques). Nunca el cuerpo
de las peticiones: solo método, ruta y resultado. Caduca a los
``ACCESS_LOG_RETENTION_DAYS`` días (0072).
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from ocabra.database import Base


class AccessLogEntry(Base):
    __tablename__ = "access_log"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    #: ``panel`` (api) o ``gateway`` (servicios interactivos).
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    #: ``login``, ``login_failed``, ``logout``, ``action``, ``page``,
    #: ``websocket``, ``service_start``, ``denied``.
    event: Mapped[str] = mapped_column(String(32), nullable=False)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    #: Nombre en el momento (o el intentado en un login fallido).
    username: Mapped[str | None] = mapped_column(String(128))
    #: IP real del cliente (None en modo de privacidad ``zero_data``).
    client_ip: Mapped[str | None] = mapped_column(String(64))
    method: Mapped[str | None] = mapped_column(String(10))
    path: Mapped[str | None] = mapped_column(String(512))
    #: Servicio del gateway (``comfyui``, ``a1111``…).
    service: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[int | None] = mapped_column(Integer)
    user_agent: Mapped[str | None] = mapped_column(String(256))

    __table_args__ = (
        Index("ix_access_log_at", "at"),
        Index("ix_access_log_user_at", "user_id", "at"),
        Index("ix_access_log_ip_at", "client_ip", "at"),
    )
