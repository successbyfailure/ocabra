"""agents.subagent_reasoning: nivel de razonamiento heredado o propio como subagente

Revision ID: 0068
Revises: 0067
"""

import sqlalchemy as sa

from alembic import op

revision = "0068"
down_revision = "0067"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "agents",
        sa.Column(
            "subagent_reasoning",
            sa.String(16),
            nullable=False,
            server_default="inherit",
        ),
    )


def downgrade() -> None:
    op.drop_column("agents", "subagent_reasoning")
