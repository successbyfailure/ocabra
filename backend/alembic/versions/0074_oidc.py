"""OIDC: identidad del proveedor en users y origen de las API keys

users.oidc_issuer/oidc_subject (únicos juntos) se rellenan la primera vez que
el usuario entra con el proveedor (su cuenta queda «migrada»; el login con
contraseña sigue funcionando). api_keys.origin marca las claves creadas por
intercambio de token («oidc_exchange»).

Revision ID: 0074
Revises: 0073
"""

import sqlalchemy as sa

from alembic import op

revision = "0074"
down_revision = "0073"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("users", sa.Column("oidc_issuer", sa.Text(), nullable=True))
    op.add_column("users", sa.Column("oidc_subject", sa.Text(), nullable=True))
    op.add_column("users", sa.Column("oidc_linked_at", sa.DateTime(timezone=True), nullable=True))
    op.create_index("uq_users_oidc_identity", "users", ["oidc_issuer", "oidc_subject"], unique=True)
    op.add_column("api_keys", sa.Column("origin", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("api_keys", "origin")
    op.drop_index("uq_users_oidc_identity", table_name="users")
    op.drop_column("users", "oidc_linked_at")
    op.drop_column("users", "oidc_subject")
    op.drop_column("users", "oidc_issuer")
