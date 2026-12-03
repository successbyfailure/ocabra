"""datasets y trabajos de entrenamiento

Revision ID: 0063
Revises: 0062
"""

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "0063"
down_revision = "0062"
branch_labels = None
depends_on = None

JSONB = postgresql.JSONB(none_as_null=True)


def upgrade() -> None:
    op.create_table(
        "training_datasets",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False, unique=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("recipe", postgresql.JSONB(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default="draft"),
        sa.Column("stats", JSONB, nullable=True),
        sa.Column("progress", JSONB, nullable=True),
        sa.Column("train_examples", sa.Integer(), nullable=True),
        sa.Column("eval_examples", sa.Integer(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_by", sa.Uuid(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("built_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_training_datasets_status", "training_datasets", ["status"])
    op.create_table(
        "training_jobs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column(
            "dataset_id",
            sa.Uuid(),
            sa.ForeignKey("training_datasets.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("base_model", sa.Text(), nullable=False),
        sa.Column("served_model_id", sa.Text(), nullable=True),
        sa.Column("params", postgresql.JSONB(), nullable=False, server_default="{}"),
        sa.Column("target", sa.Text(), nullable=False),
        sa.Column("target_spec", postgresql.JSONB(), nullable=False, server_default="{}"),
        sa.Column("status", sa.Text(), nullable=False, server_default="queued"),
        sa.Column("phase", sa.Text(), nullable=True),
        sa.Column("progress", JSONB, nullable=True),
        sa.Column("curve", JSONB, nullable=True),
        sa.Column("report", JSONB, nullable=True),
        sa.Column("artifacts", JSONB, nullable=True),
        sa.Column("profile_id", sa.Text(), nullable=True),
        sa.Column("pod_id", sa.Text(), nullable=True),
        sa.Column("cost_per_hr", sa.Float(), nullable=True),
        sa.Column("token_hash", sa.Text(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_by", sa.Uuid(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_training_jobs_status", "training_jobs", ["status"])


def downgrade() -> None:
    op.drop_index("ix_training_jobs_status", table_name="training_jobs")
    op.drop_table("training_jobs")
    op.drop_index("ix_training_datasets_status", table_name="training_datasets")
    op.drop_table("training_datasets")
