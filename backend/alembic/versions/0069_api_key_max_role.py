"""api_keys.max_role: tope de rol de la clave (menos privilegios que su dueño)

Revision ID: 0069
Revises: 0068
"""

import sqlalchemy as sa

from alembic import op

revision = "0069"
down_revision = "0068"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("api_keys", sa.Column("max_role", sa.Text(), nullable=True))
    op.create_check_constraint(
        "ck_api_keys_max_role",
        "api_keys",
        "max_role IS NULL OR max_role IN ('user', 'model_manager', 'system_admin')",
    )


def downgrade() -> None:
    op.drop_constraint("ck_api_keys_max_role", "api_keys", type_="check")
    op.drop_column("api_keys", "max_role")
