"""separate collections of documents

Revision ID: b7d2e90c41fa
Revises: a3f1c7d92e04
Create Date: 2026-12-28 23:35:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b7d2e90c41fa"
down_revision: str | Sequence[str] | None = "a3f1c7d92e04"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # A locked collection can't be changed from the app
    op.execute("""
        CREATE TABLE collections (
            id          BIGSERIAL PRIMARY KEY,
            name        TEXT NOT NULL UNIQUE,
            locked      BOOLEAN NOT NULL DEFAULT false,
            created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
        );
    """)

    # Everything ingested so far came from corpus/, which evaluation relies on
    op.execute("INSERT INTO collections (name, locked) VALUES ('Evaluation', true);")

    op.execute("""
        ALTER TABLE documents ADD COLUMN collection_id BIGINT
            REFERENCES collections(id) ON DELETE CASCADE;
    """)
    op.execute("UPDATE documents SET collection_id = (SELECT id FROM collections);")
    op.execute("ALTER TABLE documents ALTER COLUMN collection_id SET NOT NULL;")

    # The same PDF may be in two collections, but only once in each
    op.execute("ALTER TABLE documents DROP CONSTRAINT documents_content_hash_key;")
    op.execute("""
        ALTER TABLE documents ADD CONSTRAINT documents_collection_content_key
            UNIQUE (collection_id, content_hash);
    """)


def downgrade() -> None:
    # Uploaded documents have nowhere to go without collections, so they are removed
    op.execute("""
        DELETE FROM documents WHERE collection_id IN
            (SELECT id FROM collections WHERE NOT locked);
    """)
    op.execute("ALTER TABLE documents DROP COLUMN collection_id;")
    op.execute("""
        ALTER TABLE documents ADD CONSTRAINT documents_content_hash_key
            UNIQUE (content_hash);
    """)
    op.execute("DROP TABLE collections;")
