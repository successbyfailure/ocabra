"""Estadísticas de cargas y expulsiones de modelos

model_load_stats gana resultado, error, tamaño de los pesos, bytes leídos de
disco, VRAM y qué la disparó; model_unload_stats (nueva) guarda cada descarga
con su motivo, para quién se expulsó, cuánto estuvo cargado y cuántas
peticiones sirvió.

Revision ID: 0071
Revises: 0070
"""

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "0071"
down_revision = "0070"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "model_load_stats",
        sa.Column("status", sa.String(16), nullable=False, server_default="ok"),
    )
    op.add_column("model_load_stats", sa.Column("error", sa.Text(), nullable=True))
    op.add_column("model_load_stats", sa.Column("weights_bytes", sa.BigInteger(), nullable=True))
    op.add_column("model_load_stats", sa.Column("disk_read_bytes", sa.BigInteger(), nullable=True))
    op.add_column("model_load_stats", sa.Column("vram_mb", sa.Integer(), nullable=True))
    op.add_column("model_load_stats", sa.Column("trigger", sa.String(32), nullable=True))
    op.create_table(
        "model_unload_stats",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("model_id", sa.String(512), nullable=False),
        sa.Column("backend_type", sa.String(64), nullable=True),
        sa.Column("unloaded_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("loaded_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("residency_s", sa.Float(), nullable=True),
        sa.Column("requests_served", sa.Integer(), nullable=True),
        sa.Column("reason", sa.String(64), nullable=False),
        sa.Column("evicted_for", sa.String(512), nullable=True),
        sa.Column("gpu_indices", sa.Text(), nullable=True),
        sa.Column("vram_mb", sa.Integer(), nullable=True),
    )
    op.create_index(
        "ix_model_unload_stats_unloaded_at_model",
        "model_unload_stats",
        ["unloaded_at", "model_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_model_unload_stats_unloaded_at_model", table_name="model_unload_stats")
    op.drop_table("model_unload_stats")
    for column in ("trigger", "vram_mb", "disk_read_bytes", "weights_bytes", "error", "status"):
        op.drop_column("model_load_stats", column)
