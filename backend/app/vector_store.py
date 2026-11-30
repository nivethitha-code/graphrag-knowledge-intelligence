"""Vector search on PostgreSQL + pgvector.

Three things are searchable by meaning:

* chunks       - text chunks of every document (classic vector RAG)
* entities     - knowledge-graph entities ("name (TYPE): description"), used to find
                 the entry points into the graph for a question
* communities  - community reports (used by global search)

We compute embeddings ourselves (FastEmbed) and store them in `vector(384)` columns.
`a <=> b` is pgvector's cosine *distance*, so similarity = 1 - distance. The HNSW
indexes created in db.py make these ORDER BY ... LIMIT k queries fast.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .db import Database


@dataclass
class Hit:
    id: str
    text: str
    metadata: dict
    similarity: float


class VectorStore:
    def __init__(self, db: Database):
        self.db = db

    # ---- writes ----------------------------------------------------------------
    def add_chunks(self, ids, texts, embeddings, metadatas):
        rows = [
            (i, m["doc_id"], m["index"], t, np.asarray(e, dtype=np.float32))
            for i, t, e, m in zip(ids, texts, embeddings, metadatas)
        ]
        with self.db.connection() as conn, conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks (id, doc_id, chunk_index, content, embedding) VALUES (%s, %s, %s, %s, %s)
                   ON CONFLICT (id) DO UPDATE SET content = EXCLUDED.content, embedding = EXCLUDED.embedding""",
                rows,
            )

    def upsert_entities(self, ids, texts, embeddings, metadatas=None):
        """Attach embeddings to entity rows (the rows themselves are written by the graph store)."""
        rows = [(t, np.asarray(e, dtype=np.float32), i) for i, t, e in zip(ids, texts, embeddings)]
        with self.db.connection() as conn, conn.cursor() as cur:
            cur.executemany("UPDATE entities SET embedding_text = %s, embedding = %s WHERE id = %s", rows)

    def delete_document(self, doc_id: str):
        # chunks and extractions are removed by ON DELETE CASCADE when the document row is deleted
        with self.db.connection() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))

    # ---- reads -----------------------------------------------------------------
    def _search(self, sql: str, embedding, k: int) -> list[dict]:
        q = np.asarray(embedding, dtype=np.float32)
        with self.db.connection() as conn:
            return conn.execute(sql, {"q": q, "k": k}).fetchall()

    def search_chunks(self, embedding, k) -> list[Hit]:
        rows = self._search(
            # only documents that finished processing (not ones still being ingested, or failed)
            """SELECT c.id, c.content, c.doc_id, c.chunk_index, 1 - (c.embedding <=> %(q)s) AS similarity
               FROM chunks c JOIN documents d ON d.id = c.doc_id AND d.status = 'ready'
               ORDER BY c.embedding <=> %(q)s LIMIT %(k)s""",
            embedding, k,
        )
        return [Hit(r["id"], r["content"], {"doc_id": r["doc_id"], "index": r["chunk_index"]}, r["similarity"]) for r in rows]

    def search_entities(self, embedding, k) -> list[Hit]:
        rows = self._search(
            """SELECT id, embedding_text, name, type, 1 - (embedding <=> %(q)s) AS similarity
               FROM entities WHERE embedding IS NOT NULL
               ORDER BY embedding <=> %(q)s LIMIT %(k)s""",
            embedding, k,
        )
        return [Hit(r["id"], r["embedding_text"] or "", {"name": r["name"], "type": r["type"]}, r["similarity"]) for r in rows]

    def search_communities(self, embedding, k) -> list[Hit]:
        rows = self._search(
            """SELECT id, title, summary, size, 1 - (embedding <=> %(q)s) AS similarity
               FROM communities WHERE embedding IS NOT NULL
               ORDER BY embedding <=> %(q)s LIMIT %(k)s""",
            embedding, k,
        )
        return [Hit(str(r["id"]), r["summary"], {"title": r["title"], "size": r["size"]}, r["similarity"]) for r in rows]

    def get_chunks(self, ids: list[str], query_embedding: list[float] | None = None) -> list[Hit]:
        """Fetch chunks by id; if a query embedding is given, also score them against it."""
        if not ids:
            return []
        with self.db.connection() as conn:
            if query_embedding is None:
                rows = conn.execute(
                    "SELECT id, content, doc_id, chunk_index, 0.0 AS similarity FROM chunks WHERE id = ANY(%s)",
                    (list(ids),),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT id, content, doc_id, chunk_index, 1 - (embedding <=> %s) AS similarity
                       FROM chunks WHERE id = ANY(%s)""",
                    (np.asarray(query_embedding, dtype=np.float32), list(ids)),
                ).fetchall()
        by_id = {r["id"]: Hit(r["id"], r["content"], {"doc_id": r["doc_id"], "index": r["chunk_index"]}, float(r["similarity"])) for r in rows}
        return [by_id[i] for i in ids if i in by_id]

    def count_chunks(self) -> int:
        with self.db.connection() as conn:
            return conn.execute("SELECT count(*) AS n FROM chunks").fetchone()["n"]
