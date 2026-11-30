"""FastAPI application - the HTTP API used by the Next.js frontend.

Run with:  uv run uvicorn app.main:app --reload --port 8000
Docs at:   http://localhost:8000/docs
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .config import BACKEND_DIR, get_settings
from .graph_store import entity_key
from .llm import LLMError
from .security import ACCESS_KEY_HEADER, RateLimiter, key_matches
from .services import Services

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
SAMPLES_DIR = BACKEND_DIR / "sample_docs"

services: Services | None = None
limiters: dict[str, RateLimiter] = {}

# Endpoints that cost LLM calls (or heavy work) and are therefore rate limited.
QUERY_PATHS = {"/api/query"}
UPLOAD_PATHS = {"/api/documents", "/api/documents/text", "/api/samples/load", "/api/communities/build",
                "/api/graph/rebuild"}


def svc() -> Services:
    assert services is not None
    return services


@asynccontextmanager
async def lifespan(app: FastAPI):
    global services
    if services is None:  # tests may inject their own Services
        services = Services(get_settings())
    s = services.settings
    limiters["query"] = RateLimiter(s.rate_limit_queries_per_minute)
    limiters["upload"] = RateLimiter(s.rate_limit_uploads_per_minute)
    if not s.app_access_key:
        logging.getLogger(__name__).warning(
            "APP_ACCESS_KEY is not set - the API is open to anyone who can reach it. Set it before hosting publicly."
        )
    yield
    services.close()


app = FastAPI(title="GraphRAG Knowledge Intelligence API", version="1.0.0", lifespan=lifespan)
log = logging.getLogger(__name__)


# Registered BEFORE the CORS middleware so it runs *inside* it: an unexpected crash then
# becomes a JSON 500 that still carries CORS headers, and the browser can show the real
# error instead of "cannot reach the backend".
@app.middleware("http")
async def unhandled_errors_as_json(request, call_next):
    try:
        return await call_next(request)
    except Exception as exc:  # noqa: BLE001
        log.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": f"Internal error: {type(exc).__name__}: {exc}"})


def _client_id(request) -> str:
    # Behind a host's proxy (Render, Railway, ...) the real client is the first X-Forwarded-For entry.
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")


# Also inside CORS (registered before it), so a 401/429 still reaches the browser readably.
@app.middleware("http")
async def access_key_and_rate_limit(request, call_next):
    path = request.url.path
    if request.method == "OPTIONS" or not path.startswith("/api/") or path == "/api/health" or services is None:
        return await call_next(request)
    expected = services.settings.app_access_key
    if expected and not key_matches(expected, request.headers.get(ACCESS_KEY_HEADER)):
        return JSONResponse(status_code=401, content={"detail": "Access key required - enter the key for this app."})
    if request.method == "POST":
        kind = "query" if path in QUERY_PATHS else "upload" if path in UPLOAD_PATHS or path.endswith("/retry") else None
        if kind and (wait := limiters[kind].retry_after(_client_id(request))):
            return JSONResponse(
                status_code=429, headers={"Retry-After": str(wait)},
                content={"detail": f"Too many requests - please wait {wait} seconds and try again."},
            )
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_origin_regex=get_settings().cors_origin_regex or None,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Retry-After"],
)


# ------------------------------------------------------------------ schemas
class TextDocument(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=20)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    mode: Literal["graph", "vector", "global"] = "graph"
    history: list[ChatTurn] = []


# ------------------------------------------------------------------ system
@app.get("/api/health")
def health():
    s = svc().settings
    return {
        "status": "ok",
        "auth_required": bool(s.app_access_key),
        "llm_configured": svc().llm is not None,
        "llm_provider": s.llm_provider,
        "llm_model": s.llm_model or None,
        "embedding_model": s.embedding_model,
    }


@app.get("/api/stats")
def stats():
    sv = svc()
    docs = sv.docs.all()
    with sv.kg.lock:
        graph = sv.kg.stats()
    return {
        "documents": len(docs),
        "documents_ready": sum(d["status"] == "ready" for d in docs),
        "chunks": sv.vectors.count_chunks(),
        **graph,
        "communities": len(sv.communities()),
        "community_status": sv.community_status,
    }


# ------------------------------------------------------------------ documents
@app.get("/api/documents")
def list_documents():
    return svc().docs.all()


@app.post("/api/documents", status_code=202)
async def upload_documents(files: list[UploadFile] = File(...)):
    max_bytes = svc().settings.max_upload_mb * 1024 * 1024
    created, errors = [], []
    for f in files:
        name = f.filename or "upload.txt"
        try:
            data = await f.read(max_bytes + 1)  # never read more than the limit into memory
            if len(data) > max_bytes:
                raise ValueError(f"{name} is larger than the {svc().settings.max_upload_mb} MB upload limit.")
            created.append(svc().submit(name, data))
        except ValueError as exc:
            errors.append({"filename": name, "error": str(exc)})
    if not created and errors:  # nothing accepted: report every file's reason, not just the first
        raise HTTPException(400, detail="\n".join(e["error"] for e in errors))
    return {"documents": created, "errors": errors}


@app.post("/api/documents/text", status_code=202)
def add_text_document(body: TextDocument):
    title = body.title if body.title.lower().endswith((".txt", ".md")) else f"{body.title}.txt"
    try:
        return svc().submit(title, body.text.encode())
    except ValueError as exc:  # e.g. the same text was already uploaded
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/samples")
def list_samples():
    return sorted(p.name for p in SAMPLES_DIR.glob("*") if p.suffix in {".txt", ".md"})


@app.post("/api/samples/load", status_code=202)
def load_samples():
    sv = svc()
    # A sample that failed earlier (e.g. before the LLM was configured) is replaced, not skipped.
    for d in sv.docs.all():
        if d["status"] == "failed" and (SAMPLES_DIR / d["filename"]).exists():
            sv.request_delete(d["id"])
    existing = {d["filename"] for d in sv.docs.all() if d["status"] not in ("failed", "deleting")}
    created, skipped = [], []
    for p in sorted(SAMPLES_DIR.glob("*")):
        if p.suffix not in {".txt", ".md"} or p.name in existing:
            continue
        try:
            created.append(sv.submit(p.name, p.read_bytes()))
        except ValueError as exc:  # e.g. same content already uploaded under another name
            skipped.append({"filename": p.name, "error": str(exc)})
    return {"documents": created, "errors": skipped}


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str):
    doc = svc().docs.get(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    return {**doc, "text": svc().docs.text(doc_id)}


@app.post("/api/documents/{doc_id}/retry", status_code=202)
def retry_document(doc_id: str):
    """Re-extract only the chunks that failed (e.g. after a rate limit or running out of credits)."""
    sv = svc()
    if sv.llm is None:
        raise HTTPException(503, "LLM is not configured - set it up in backend/.env")
    try:
        return sv.retry(doc_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.delete("/api/documents/{doc_id}", status_code=202)
def delete_document(doc_id: str):
    doc = svc().docs.get(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    if doc["status"] == "processing":
        raise HTTPException(409, "Document is still being processed - try again when it finishes.")
    svc().request_delete(doc_id)
    return {"ok": True}


# ------------------------------------------------------------------ graph
@app.get("/api/graph")
def get_graph(limit: int = Query(300, ge=1, le=5000), types: str | None = None, doc_id: str | None = None,
              community: int | None = None):
    """Nodes/links for visualisation: the `limit` most connected entities matching the filters."""
    kg = svc().kg
    wanted = {t.strip().upper() for t in types.split(",")} if types else None
    with kg.lock:
        keys = [
            k for k, n in kg.g.nodes(data=True)
            if (not wanted or n["type"] in wanted)
            and (not doc_id or doc_id in n["doc_ids"])
            and (community is None or n.get("community") == community)
        ]
        keys = sorted(keys, key=lambda k: -kg.g.degree(k))[:limit]
        keep = set(keys)
        nodes = [kg.node_summary(k) for k in keys]
        links = [
            {"source": s, "target": t, "relation": r, "weight": d["weight"]}
            for s, t, r, d in kg.g.edges(keys=True, data=True)
            if s in keep and t in keep
        ]
    return {"nodes": nodes, "links": links, "total_nodes": kg.g.number_of_nodes()}


@app.get("/api/entities")
def search_entities(q: str = Query("", max_length=200), type: str | None = None, limit: int = Query(20, ge=1, le=200)):
    sv = svc()
    wanted = type.upper() if type else None
    # The slow part (embedding + vector search) runs first, outside the lock...
    semantic = sv.vectors.search_entities(sv.embedder.embed_query(q), limit) if q else []
    # ...then every read of the in-memory graph happens under one lock, so a rebuild
    # running on the ingest thread can't swap the graph out halfway through.
    with sv.kg.lock:
        g = sv.kg.g
        candidates = [k for k, n in g.nodes(data=True) if not wanted or n["type"] == wanted]
        if not q:
            keys = sorted(candidates, key=lambda k: -g.degree(k))[:limit]
            return [sv.kg.node_summary(k) for k in keys]
        ql = q.lower()
        exact = [k for k in candidates if ql in g.nodes[k]["name"].lower()]
        exact.sort(key=lambda k: (not g.nodes[k]["name"].lower().startswith(ql), -g.degree(k)))
        keys = exact[:limit]
        for h in semantic:  # top up with semantic matches that are actually similar
            if len(keys) >= limit or h.similarity < sv.settings.entity_search_min_similarity:
                break
            if h.id in g and h.id not in keys and (not wanted or g.nodes[h.id]["type"] == wanted):
                keys.append(h.id)
        return [sv.kg.node_summary(k) for k in keys]


@app.get("/api/entities/{key:path}")
def get_entity(key: str):
    sv = svc()
    with sv.kg.lock:
        if key not in sv.kg.g:
            key = entity_key(key)
            if key not in sv.kg.g:
                raise HTTPException(404, "Entity not found")
        node = sv.kg.g.nodes[key]
        detail = {
            **sv.kg.node_summary(key),
            "descriptions": node["descriptions"],
            "relationships": sv.kg.edges_of(key),
            "documents": [{"id": d, "name": sv.docs.name(d)} for d in node["doc_ids"]],
        }
        chunk_ids = node["chunk_ids"][:6]
    detail["mentions"] = [
        {"chunk_id": h.id, "doc_name": sv.docs.name(h.metadata.get("doc_id", "")), "text": h.text}
        for h in sv.vectors.get_chunks(chunk_ids)
    ]
    return detail


@app.post("/api/graph/rebuild", status_code=202)
def rebuild_graph():
    """Rebuild the graph from cached LLM extractions (free - no LLM calls).
    Useful after improving entity resolution or extraction clean-up code."""
    svc().queue.submit(svc().rebuild_graph)
    return {"ok": True}


@app.get("/api/graph/path")
def find_path(source: str = Query(min_length=1, max_length=200), target: str = Query(min_length=1, max_length=200)):
    """How are two entities connected? Returns up to 3 shortest paths (any edge direction)."""
    sv = svc()
    with sv.kg.lock:
        a = source if source in sv.kg.g else entity_key(source)
        b = target if target in sv.kg.g else entity_key(target)
        for k, raw in ((a, source), (b, target)):
            if k not in sv.kg.g:
                raise HTTPException(404, f"Entity not found: {raw}")
        if a == b:
            raise HTTPException(400, "Pick two different entities to find a connection.")
        paths = sv.kg.shortest_paths(a, b, max_paths=3, cutoff=6)
        result = []
        for p in paths:
            steps = []
            for u, v in zip(p, p[1:]):
                steps.append({"from": sv.kg.g.nodes[u]["name"], "to": sv.kg.g.nodes[v]["name"],
                              "relationships": sv.kg.edges_between(u, v)})
            result.append({"nodes": [sv.kg.node_summary(k) for k in p], "steps": steps})
    return {"source": a, "target": b, "paths": result}


# ------------------------------------------------------------------ communities
@app.get("/api/communities")
def get_communities():
    return {"status": svc().community_status, "communities": svc().communities()}


@app.post("/api/communities/build", status_code=202)
def build_communities():
    sv = svc()
    if sv.llm is None:
        raise HTTPException(503, "LLM is not configured - set it up in backend/.env")
    if sv.community_status["status"] == "running":
        raise HTTPException(409, "Community build already running")
    if sv.kg.g.number_of_nodes() == 0:
        raise HTTPException(400, "The knowledge graph is empty - upload documents first.")
    sv.community_status.update(status="running", error=None)
    sv.queue.submit(sv.build_communities)  # same queue as ingestion -> never runs mid-merge
    return {"ok": True}


# ------------------------------------------------------------------ question answering
@app.post("/api/query")
def query(req: QueryRequest):
    sv = svc()
    if sv.llm is None:
        raise HTTPException(503, "LLM is not configured - set LLM_PROVIDER, LLM_MODEL and LLM_API_KEY in backend/.env")
    try:
        return sv.engine.ask(req.question, req.mode, [t.model_dump() for t in req.history])
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(502, str(exc)) from exc
