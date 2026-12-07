"""api_keys.request_class: clase de petición de la clave (interactiva o de fondo)

Revision ID: 0066
Revises: 0065
"""

import sqlalchemy as sa

from alembic import op

revision = "0066"
down_revision = "0065"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "api_keys",
        sa.Column(
            "request_class",
            sa.Text(),
            nullable=False,
            server_default="interactive",
        ),
    )
    op.create_check_constraint(
        "ck_api_keys_request_class",
        "api_keys",
        "request_class IN ('interactive', 'background')",
    )


def downgrade() -> None:
    op.drop_constraint("ck_api_keys_request_class", "api_keys", type_="check")
    op.drop_column("api_keys", "request_class")
