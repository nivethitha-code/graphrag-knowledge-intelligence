"""Wires everything together and runs the ingestion pipeline.

Ingestion pipeline for one document:
    load text -> chunk -> embed chunks (chunks table, pgvector)
              -> LLM extracts entities/relationships per chunk (in parallel)
              -> store raw extractions (extractions table)
              -> merge into knowledge graph (entities / relationships tables)
              -> embed entities (entities.embedding)

The raw per-chunk extractions are the source of truth for the graph: deleting a
document just rebuilds the graph from the remaining extractions - no LLM calls needed.
"""

from __future__ import annotations

import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from psycopg.types.json import Jsonb

from .chunking import chunk_text, load_text
from .communities import build_reports, report_text
from .config import Settings
from .db import Database
from .embeddings import Embedder
from .extraction import extract_from_chunk
from .graph_store import KnowledgeGraph
from .llm import LLMClient, build_llm
from .query import QueryEngine
from .vector_store import VectorStore

log = logging.getLogger(__name__)

# API field name -> documents table column
_DOC_COLUMNS = {
    "status": "status", "progress": "progress", "error": "error", "size": "size_bytes",
    "chunks": "chunk_count", "entities": "entity_count", "relationships": "relationship_count",
}


class DocumentRegistry:
    """Uploaded documents and their processing status (the `documents` table)."""

    def __init__(self, db: Database):
        self.db = db
        # Anything that was mid-processing when the server stopped can't resume.
        with self.db.connection() as conn:
            conn.execute(
                """UPDATE documents SET status = 'failed', error = 'Server restarted during processing - please re-upload.'
                   WHERE status IN ('queued', 'processing')"""
            )
            # failed documents keep their row (so the user sees the error) but no searchable data
            conn.execute("DELETE FROM chunks WHERE doc_id IN (SELECT id FROM documents WHERE status = 'failed')")
            conn.execute("DELETE FROM extractions WHERE doc_id IN (SELECT id FROM documents WHERE status = 'failed')")
            # a delete that was interrupted is simply finished on the next start
            self.interrupted_deletes = conn.execute("DELETE FROM documents WHERE status = 'deleting'").rowcount

    @staticmethod
    def _to_api(r: dict) -> dict:
        return {
            "id": r["id"], "filename": r["filename"], "size": r["size_bytes"], "status": r["status"],
            "progress": r["progress"], "chunks": r["chunk_count"], "entities": r["entity_count"],
            "relationships": r["relationship_count"], "error": r["error"],
            "created_at": r["created_at"].timestamp(),
        }

    _COLS = "id, filename, size_bytes, status, progress, chunk_count, entity_count, relationship_count, error, created_at"

    def create(self, filename: str, size: int, content: str) -> dict:
        with self.db.connection() as conn:
            row = conn.execute(
                f"INSERT INTO documents (id, filename, size_bytes, content) VALUES (%s, %s, %s, %s) RETURNING {self._COLS}",
                (uuid.uuid4().hex[:12], filename, size, content),
            ).fetchone()
        return self._to_api(row)

    def update(self, doc_id: str, **fields):
        cols = {_DOC_COLUMNS[k]: v for k, v in fields.items()}
        if not cols:
            return
        assignments = ", ".join(f"{c} = %({c})s" for c in cols)
        with self.db.connection() as conn:
            conn.execute(f"UPDATE documents SET {assignments} WHERE id = %(id)s", {**cols, "id": doc_id})

    def get(self, doc_id: str) -> dict | None:
        with self.db.connection() as conn:
            row = conn.execute(f"SELECT {self._COLS} FROM documents WHERE id = %s", (doc_id,)).fetchone()
        return self._to_api(row) if row else None

    def find_duplicate(self, content: str) -> str | None:
        """Filename of an existing (non-failed) document with exactly the same text, if any."""
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT filename FROM documents WHERE content_hash = md5(%s) AND status NOT IN ('failed', 'deleting') LIMIT 1",
                (content,),
            ).fetchone()
        return row["filename"] if row else None

    def text(self, doc_id: str) -> str:
        with self.db.connection() as conn:
            row = conn.execute("SELECT content FROM documents WHERE id = %s", (doc_id,)).fetchone()
        return row["content"] if row else ""

    def delete(self, doc_id: str):
        # ON DELETE CASCADE also removes the document's chunks and extractions
        with self.db.connection() as conn:
            conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,))

    def all(self) -> list[dict]:
        with self.db.connection() as conn:
            rows = conn.execute(f"SELECT {self._COLS} FROM documents ORDER BY created_at DESC").fetchall()
        return [self._to_api(r) for r in rows]

    def name(self, doc_id: str) -> str:
        with self.db.connection() as conn:
            row = conn.execute("SELECT filename FROM documents WHERE id = %s", (doc_id,)).fetchone()
        return row["filename"] if row else "unknown document"


class Services:
    def __init__(self, settings: Settings, llm: LLMClient | None = None, embedder: Embedder | None = None,
                 db: Database | None = None):
        self.settings = settings
        self.db = db or Database(settings.database_url, settings.embedding_dim)
        self.llm = llm if llm is not None else build_llm(settings)
        self.embedder = embedder or Embedder(settings.embedding_model)
        self.vectors = VectorStore(self.db)
        self.kg = KnowledgeGraph(self.db)
        self.docs = DocumentRegistry(self.db)
        self.engine = QueryEngine(
            settings=settings, llm=self.llm, embedder=self.embedder, vectors=self.vectors,
            kg=self.kg, load_communities=self.communities, doc_name=self.docs.name,
        )
        # Documents are processed one at a time (each one in parallel internally),
        # which keeps graph merges simple and avoids hammering rate limits.
        self.queue = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")
        # Every entity gets a community when they are built, so an entity without one was added
        # afterwards: derive "stale" from the data so it survives a restart.
        with self.db.connection() as conn:
            stale = conn.execute(
                "SELECT EXISTS (SELECT 1 FROM communities) AND EXISTS (SELECT 1 FROM entities WHERE community IS NULL) AS s"
            ).fetchone()["s"]
        self.community_status = {"status": "idle", "error": None, "stale": stale}
        if self.docs.interrupted_deletes:
            self.rebuild_graph()

    def close(self):
        self.queue.shutdown(wait=False, cancel_futures=True)
        self.db.close()

    # ---------------------------------------------------------------- ingestion
    def submit(self, filename: str, data: bytes) -> dict:
        text = load_text(filename, data)  # raises ValueError for unsupported/bad files early
        text = text.replace("\x00", "")  # Postgres TEXT can't store NUL bytes
        if not text.strip():
            raise ValueError(f"No text could be extracted from {filename}")
        if existing := self.docs.find_duplicate(text):
            raise ValueError(f"{filename} has the same content as the already uploaded '{existing}'.")
        doc = self.docs.create(filename, len(data), text)
        self.queue.submit(self._process_safe, doc["id"])
        return doc

    def retry(self, doc_id: str) -> dict:
        """Re-run a failed or partially failed document. Chunks that were already extracted
        successfully are reused, so only the failed chunks cost LLM calls."""
        doc = self.docs.get(doc_id)
        if doc is None:
            raise LookupError("Document not found")
        if not (doc["status"] == "failed" or (doc["status"] == "ready" and doc["error"])):
            raise ValueError("Only failed or partially failed documents can be retried.")
        if doc["status"] == "failed" and (existing := self.docs.find_duplicate(self.docs.text(doc_id))):
            raise ValueError(f"The same content was uploaded again as '{existing}' - delete this copy instead.")
        keep_on_failure = doc["status"] == "ready"  # a partial document stays usable if the retry fails
        self.docs.update(doc_id, status="queued", progress=0.0)
        self.queue.submit(self._process_safe, doc_id, keep_on_failure)
        return {**doc, "status": "queued", "progress": 0.0}

    def _process_safe(self, doc_id: str, keep_on_failure: bool = False):
        try:
            self.process(doc_id)
        except Exception as exc:  # noqa: BLE001
            log.exception("Ingestion failed for %s", doc_id)
            if keep_on_failure:  # retry of a partly-extracted document: keep what it had
                self.docs.update(doc_id, status="ready", progress=1.0, error=f"Retry failed: {exc}")
                return
            # A failed document must not feed answers: drop whatever was stored for it so far.
            with self.db.connection() as conn:
                conn.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
                conn.execute("DELETE FROM extractions WHERE doc_id = %s", (doc_id,))
            self.docs.update(doc_id, status="failed", chunks=0, error=str(exc))

    def process(self, doc_id: str):
        if self.llm is None:
            raise RuntimeError("LLM is not configured - set it up in backend/.env and restart the server.")
        doc = self.docs.get(doc_id)
        if doc is None or doc["status"] == "deleting":
            return
        s = self.settings
        text = self.docs.text(doc_id)
        self.docs.update(doc_id, status="processing", progress=0.02)

        # 1) chunk + embed
        chunks = chunk_text(doc_id, text, s.chunk_size, s.chunk_overlap)
        if not chunks:
            raise ValueError("The document contains no usable text.")
        embeddings = self.embedder.embed_passages([c.text for c in chunks])
        self.vectors.add_chunks(
            ids=[c.id for c in chunks], texts=[c.text for c in chunks], embeddings=embeddings,
            metadatas=[{"doc_id": doc_id, "index": c.index} for c in chunks],
        )
        self.docs.update(doc_id, chunks=len(chunks), progress=0.1)

        # 2) LLM extraction, several chunks in parallel. On a retry, chunks that were
        #    extracted successfully before are reused instead of paying for them again.
        with self.db.connection() as conn:
            cached = {
                r["chunk_id"]: {"entities": r["entities"], "relationships": r["relationships"]}
                for r in conn.execute(
                    "SELECT chunk_id, entities, relationships FROM extractions WHERE doc_id = %s AND error IS NULL",
                    (doc_id,),
                )
            }
        is_retry = bool(cached)
        done = sum(1 for c in chunks if c.id in cached)
        lock = threading.Lock()

        def work(chunk):
            nonlocal done
            if chunk.id in cached:
                return chunk, cached[chunk.id]
            try:
                result = extract_from_chunk(self.llm, chunk.text, s.entity_types, s.extraction_model or None)
            except Exception as exc:  # noqa: BLE001 - skip a bad chunk, keep the document
                log.warning("Extraction failed for chunk %s: %s", chunk.id, exc)
                result = {"entities": [], "relationships": [], "error": str(exc)}
            with lock:
                done += 1
                self.docs.update(doc_id, progress=round(0.1 + 0.8 * done / len(chunks), 3))
            return chunk, result

        with ThreadPoolExecutor(max_workers=s.extraction_workers) as pool:
            results = list(pool.map(work, chunks))
        failed = sum(1 for _, r in results if "error" in r)
        if failed == len(chunks):
            raise RuntimeError(f"Entity extraction failed for every chunk. Last error: {results[-1][1]['error']}")
        self._save_extractions(doc_id, results)
        extractions = [(c.id, r) for c, r in results]

        error = f"{failed} of {len(chunks)} chunks failed extraction" if failed else None
        counts = dict(
            entities=sum(len(r["entities"]) for _, r in extractions),
            relationships=sum(len(r["relationships"]) for _, r in extractions),
        )

        # 3) merge into the graph + index entities
        if is_retry:
            # The document's earlier extractions may already be in the graph; merging again would
            # double-count them, so rebuild the graph from all stored extractions instead.
            self.docs.update(doc_id, status="ready", progress=1.0, error=error, **counts)
            self.rebuild_graph()
            return
        touched = self.kg.add_document(doc_id, extractions)
        self.kg.save()
        self._index_entities(touched)

        self.community_status["stale"] = True
        self.docs.update(doc_id, status="ready", progress=1.0, error=error, **counts)

    def _save_extractions(self, doc_id: str, results):
        rows = [
            (c.id, doc_id, c.index, Jsonb(r["entities"]), Jsonb(r["relationships"]), r.get("error"))
            for c, r in results
        ]
        with self.db.connection() as conn, conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO extractions (chunk_id, doc_id, chunk_index, entities, relationships, error)
                   VALUES (%s, %s, %s, %s, %s, %s)
                   ON CONFLICT (chunk_id) DO UPDATE SET entities = EXCLUDED.entities,
                     relationships = EXCLUDED.relationships, error = EXCLUDED.error""",
                rows,
            )

    def _index_entities(self, keys):
        """Embed entities whose text changed (unchanged ones keep their stored embedding)."""
        keys = [k for k in keys if k in self.kg.g]
        if not keys:
            return
        with self.kg.lock:
            texts = {k: self.kg.entity_text(k) for k in keys}
        with self.db.connection() as conn:
            current = {
                r["id"]: r["embedding_text"]
                for r in conn.execute("SELECT id, embedding_text FROM entities WHERE id = ANY(%s)", (keys,))
            }
        changed = [k for k in keys if current.get(k) != texts[k]]
        if changed:
            self.vectors.upsert_entities(changed, [texts[k] for k in changed],
                                         self.embedder.embed_passages([texts[k] for k in changed]))

    def request_delete(self, doc_id: str):
        """Deletes go through the same queue as ingestion, so they never race a graph merge."""
        self.docs.update(doc_id, status="deleting")
        self.queue.submit(self.delete_document, doc_id)

    def delete_document(self, doc_id: str):
        self.docs.delete(doc_id)  # cascades to chunks + extractions
        self.rebuild_graph()

    def rebuild_graph(self):
        """Rebuild the graph from the stored extractions (no LLM calls)."""
        by_doc: dict[str, list[tuple[str, dict]]] = {}
        with self.db.connection() as conn:
            rows = conn.execute(
                """SELECT e.doc_id, e.chunk_id, e.entities, e.relationships
                   FROM extractions e JOIN documents d ON d.id = e.doc_id
                   WHERE d.status = 'ready'
                   ORDER BY d.created_at, e.chunk_index"""
            ).fetchall()
        for r in rows:
            by_doc.setdefault(r["doc_id"], []).append(
                (r["chunk_id"], {"entities": r["entities"], "relationships": r["relationships"]})
            )
        self.kg.rebuild(by_doc)
        self.kg.save()
        self._index_entities(list(self.kg.g.nodes))
        self.community_status["stale"] = True

    # ---------------------------------------------------------------- communities
    def build_communities(self):
        if self.llm is None:
            raise RuntimeError("LLM is not configured.")
        self.community_status.update(status="running", error=None)
        try:
            reports = build_reports(self.kg, self.llm, workers=self.settings.extraction_workers)
            embeddings = self.embedder.embed_passages([report_text(r) for r in reports])
            with self.db.connection() as conn, conn.transaction(), conn.cursor() as cur:
                cur.execute("DELETE FROM communities")
                cur.executemany(
                    """INSERT INTO communities (id, title, summary, findings, size, members, top_entities, embedding)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                    [
                        (r["id"], r["title"], r["summary"], Jsonb(r["findings"]), r["size"],
                         Jsonb(r["members"]), Jsonb(r["top_entities"]), np.asarray(e, dtype=np.float32))
                        for r, e in zip(reports, embeddings)
                    ],
                )
            self.community_status.update(status="done", stale=False)
        except Exception as exc:  # noqa: BLE001
            log.exception("Community build failed")
            self.community_status.update(status="failed", error=str(exc))

    def communities(self) -> list[dict]:
        with self.db.connection() as conn:
            return conn.execute(
                "SELECT id, title, summary, findings, size, members, top_entities FROM communities ORDER BY size DESC, id"
            ).fetchall()
