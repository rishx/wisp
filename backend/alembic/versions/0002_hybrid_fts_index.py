"""Add PostgreSQL GIN full-text index on document_chunks.content for Hybrid Search.

Revision ID: 0002_hybrid_fts_index
Revises: 0001_core_schema_and_rls
Create Date: 2026-12-08
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0002_hybrid_fts_index"
down_revision: str | None = "0001_core_schema_and_rls"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 'simple' config preserves exact game/skill names, Hinglish tokens, and product SKUs
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_document_chunks_content_fts "
        "ON document_chunks USING gin (to_tsvector('simple', content));"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_document_chunks_content_fts;")
