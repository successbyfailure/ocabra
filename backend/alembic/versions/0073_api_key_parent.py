"""api_keys.parent_key_id: jerarquía de claves (una clave crea claves hijas)

Una clave creada con otra clave queda colgando de ella. Revocar la madre
revoca toda su descendencia (lo hace la aplicación, ``core/api_key_tree.py``);
borrar la fila de la madre borra las de sus hijas (ON DELETE CASCADE), para que
una hija nunca quede suelta como clave raíz con más poder del que tenía.

Revision ID: 0073
Revises: 0072
"""

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "0073"
down_revision = "0072"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "api_keys",
        sa.Column("parent_key_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.create_foreign_key(
        "fk_api_keys_parent_key_id",
        "api_keys",
        "api_keys",
        ["parent_key_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.create_index("ix_api_keys_parent_key_id", "api_keys", ["parent_key_id"])


def downgrade() -> None:
    op.drop_index("ix_api_keys_parent_key_id", table_name="api_keys")
    op.drop_constraint("fk_api_keys_parent_key_id", "api_keys", type_="foreignkey")
    op.drop_column("api_keys", "parent_key_id")
