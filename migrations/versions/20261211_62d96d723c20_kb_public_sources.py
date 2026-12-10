"""Public provenance for knowledge base documents."""

import sqlalchemy as sa
from alembic import op

revision = "62d96d723c20"
down_revision = "bf772a77013f"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("kb_documents", sa.Column("source_url", sa.String(1024)))
    op.add_column("kb_documents", sa.Column("source_path", sa.String(1024)))


def downgrade() -> None:
    op.drop_column("kb_documents", "source_path")
    op.drop_column("kb_documents", "source_url")
