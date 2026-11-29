"""proveedores de API para benchmarks

Revision ID: 0062
Revises: 0061
"""

import sqlalchemy as sa

from alembic import op

revision = "0062"
down_revision = "0061"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "benchmark_providers",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("chat_url", sa.Text(), nullable=False),
        sa.Column("api_key_encrypted", sa.Text(), nullable=False),
    )
    for table in ("benchmark_runs", "benchmark_schedules"):
        op.add_column(table, sa.Column("provider_id", sa.Uuid(), nullable=True))
        op.create_index(f"ix_{table}_provider_id", table, ["provider_id"])


def downgrade() -> None:
    for table in ("benchmark_runs", "benchmark_schedules"):
        op.drop_index(f"ix_{table}_provider_id", table_name=table)
        op.drop_column(table, "provider_id")
    op.drop_table("benchmark_providers")
