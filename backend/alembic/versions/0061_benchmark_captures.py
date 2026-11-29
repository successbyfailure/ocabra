"""capturas del runner de benchmarks y ficheros de cada intento

Revision ID: 0061
Revises: 0060
Create Date: 2026-11-29
"""

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0061"
down_revision: str | None = "0060"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "benchmark_captures",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("benchmark_runs.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column(
            "attempt_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("benchmark_attempts.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("node", sa.Text(), nullable=False, server_default=""),
        sa.Column("model", sa.Text(), nullable=True),
        sa.Column("path", sa.Text(), nullable=False),
        sa.Column("status_code", sa.Integer(), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("streamed", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("raw_bytes", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("stored_bytes", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("data", sa.LargeBinary(), nullable=False),
    )
    op.create_index("ix_benchmark_captures_run_id", "benchmark_captures", ["run_id"])
    op.create_index("ix_benchmark_captures_attempt_id", "benchmark_captures", ["attempt_id"])
    op.create_table(
        "benchmark_artifacts",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("benchmark_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "attempt_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("benchmark_attempts.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("files", postgresql.JSONB(), nullable=False, server_default="[]"),
        sa.Column("raw_bytes", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("stored_bytes", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("data", sa.LargeBinary(), nullable=False),
    )
    op.create_index("ix_benchmark_artifacts_run_id", "benchmark_artifacts", ["run_id"])


def downgrade() -> None:
    op.drop_index("ix_benchmark_artifacts_run_id", table_name="benchmark_artifacts")
    op.drop_table("benchmark_artifacts")
    op.drop_index("ix_benchmark_captures_attempt_id", table_name="benchmark_captures")
    op.drop_index("ix_benchmark_captures_run_id", table_name="benchmark_captures")
    op.drop_table("benchmark_captures")
