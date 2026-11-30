"""PostgreSQL + pgvector: the single place where all application data lives.

Tables (open them in DBeaver to look around):

  documents      uploaded documents: filename, status, counts and the full extracted text
  chunks         text chunks + their embedding (vector(384)) -> classic vector search
  extractions    raw LLM output per chunk (entities/relationships) -> lets us rebuild the graph for free
  entities       knowledge-graph nodes + an embedding of "name (TYPE): description"
  relationships  knowledge-graph edges (source -[relation]-> target)
  communities    entity clusters + LLM-written report + an embedding of the report

Similarity search uses pgvector's cosine distance operator `<=>` with HNSW indexes.
"""

from __future__ import annotations

import logging

from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

log = logging.getLogger(__name__)

TABLES = ["relationships", "communities", "extractions", "chunks", "entities", "documents"]


def schema_sql(dim: int) -> str:
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id                 TEXT PRIMARY KEY,
    filename           TEXT NOT NULL,
    size_bytes         INTEGER NOT NULL DEFAULT 0,
    status             TEXT NOT NULL DEFAULT 'queued',   -- queued | processing | ready | failed | deleting
    progress           REAL NOT NULL DEFAULT 0,
    chunk_count        INTEGER NOT NULL DEFAULT 0,
    entity_count       INTEGER NOT NULL DEFAULT 0,
    relationship_count INTEGER NOT NULL DEFAULT 0,
    error              TEXT,
    content            TEXT NOT NULL,                     -- full extracted text of the document
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- md5 of the text, computed by Postgres, used to refuse uploading the same document twice
ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash TEXT GENERATED ALWAYS AS (md5(content)) STORED;
CREATE INDEX IF NOT EXISTS documents_hash_idx ON documents(content_hash);

CREATE TABLE IF NOT EXISTS chunks (
    id          TEXT PRIMARY KEY,                         -- "<doc_id>:<index>"
    doc_id      TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content     TEXT NOT NULL,
    embedding   vector({dim}) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS extractions (
    chunk_id      TEXT PRIMARY KEY,
    doc_id        TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index   INTEGER NOT NULL,
    entities      JSONB NOT NULL DEFAULT '[]',
    relationships JSONB NOT NULL DEFAULT '[]',
    error         TEXT
);
CREATE INDEX IF NOT EXISTS extractions_doc_idx ON extractions(doc_id);

CREATE TABLE IF NOT EXISTS entities (
    id             TEXT PRIMARY KEY,                      -- normalised name, e.g. "amara okafor"
    name           TEXT NOT NULL,
    type           TEXT NOT NULL,
    description    TEXT NOT NULL DEFAULT '',
    aliases        JSONB NOT NULL DEFAULT '[]',
    descriptions   JSONB NOT NULL DEFAULT '[]',
    type_counts    JSONB NOT NULL DEFAULT '{{}}',
    chunk_ids      JSONB NOT NULL DEFAULT '[]',
    doc_ids        JSONB NOT NULL DEFAULT '[]',
    community      INTEGER,
    embedding_text TEXT,
    embedding      vector({dim})
);
CREATE INDEX IF NOT EXISTS entities_type_idx ON entities(type);
CREATE INDEX IF NOT EXISTS entities_embedding_idx ON entities USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS relationships (
    source       TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    target       TEXT NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    relation     TEXT NOT NULL,
    weight       REAL NOT NULL DEFAULT 1,
    descriptions JSONB NOT NULL DEFAULT '[]',
    chunk_ids    JSONB NOT NULL DEFAULT '[]',
    doc_ids      JSONB NOT NULL DEFAULT '[]',
    PRIMARY KEY (source, target, relation)
);
CREATE INDEX IF NOT EXISTS relationships_target_idx ON relationships(target);

CREATE TABLE IF NOT EXISTS communities (
    id           INTEGER PRIMARY KEY,
    title        TEXT NOT NULL,
    summary      TEXT NOT NULL,
    findings     JSONB NOT NULL DEFAULT '[]',
    size         INTEGER NOT NULL,
    members      JSONB NOT NULL DEFAULT '[]',
    top_entities JSONB NOT NULL DEFAULT '[]',
    embedding    vector({dim})
);
"""


class Database:
    def __init__(self, url: str, embedding_dim: int):
        self.url = url
        self.dim = embedding_dim
        # Create the extension before the pool registers the `vector` type on each connection.
        with Connection.connect(url, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self.pool = ConnectionPool(
            url, min_size=1, max_size=10, open=True,
            kwargs={"row_factory": dict_row}, configure=register_vector,
        )
        self.init_schema()

    def init_schema(self):
        with self.pool.connection() as conn:
            conn.execute(schema_sql(self.dim))

    def drop_all(self):
        """Used by tests only."""
        with self.pool.connection() as conn:
            for t in TABLES:
                conn.execute(f"DROP TABLE IF EXISTS {t} CASCADE")

    def connection(self):
        return self.pool.connection()

    def close(self):
        self.pool.close()
