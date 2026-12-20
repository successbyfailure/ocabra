"""video_jobs: vídeos generados en un nodo de la federación

Con remote_peer_id/remote_video_id el hub sabe que el trabajo vive en otro
nodo (un pod con LTX cargado): consulta allí su estado y, al acabar, se trae
el MP4 a su propio disco, con la retención de siempre.

Revision ID: 0075
Revises: 0074
"""

import sqlalchemy as sa

from alembic import op

revision = "0075"
down_revision = "0074"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("video_jobs", sa.Column("remote_peer_id", sa.Text(), nullable=True))
    op.add_column("video_jobs", sa.Column("remote_video_id", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("video_jobs", "remote_video_id")
    op.drop_column("video_jobs", "remote_peer_id")
