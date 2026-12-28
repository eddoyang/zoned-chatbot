"""page offsets and searchable chunk context

Revision ID: a3f1c7d92e04
Revises: c8dcd3c6bb84
Create Date: 2026-12-28 16:20:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a3f1c7d92e04"
down_revision: str | Sequence[str] | None = "c8dcd3c6bb84"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Where each page starts in the parsed text, so any offset maps to a page
    op.execute("""
        CREATE TABLE pages (
            doc_id      BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            page        INT NOT NULL,
            char_start  INT NOT NULL,
            PRIMARY KEY (doc_id, page)
        );
    """)

    # Search context + content; content itself stays exactly what the PDF says
    op.execute("ALTER TABLE chunks ADD COLUMN context TEXT NOT NULL DEFAULT '';")
    op.execute("ALTER TABLE chunks DROP COLUMN tsv;")
    op.execute("""
        ALTER TABLE chunks ADD COLUMN tsv TSVECTOR
            GENERATED ALWAYS AS
            (to_tsvector('english', context || ' ' || content)) STORED;
    """)
    op.execute("CREATE INDEX chunks_tsv_idx ON chunks USING gin (tsv);")


def downgrade() -> None:
    op.execute("ALTER TABLE chunks DROP COLUMN tsv;")
    op.execute("ALTER TABLE chunks DROP COLUMN context;")
    op.execute("""
        ALTER TABLE chunks ADD COLUMN tsv TSVECTOR
            GENERATED ALWAYS AS (to_tsvector('english', content)) STORED;
    """)
    op.execute("CREATE INDEX chunks_tsv_idx ON chunks USING gin (tsv);")
    op.execute("DROP TABLE pages;")
