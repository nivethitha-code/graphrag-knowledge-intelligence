# GraphRAG Knowledge Intelligence System

Ask questions that require **connecting information across many documents**. The system combines
**vector search** (finding similar text) with a **knowledge graph** (people, organizations, places,
events and concepts, plus the relationships between them).

```
"How is Sofia Reyes connected to Northwind Ventures?"

Sofia Reyes ─FOUNDED→ Lumen AI ←ACQUIRED─ Quantis Robotics ←INVESTED_IN─ Northwind Ventures
  (doc 3)                (doc 3)                                 (doc 2)
```

Plain vector RAG struggles with this question because no single chunk contains the answer. GraphRAG
finds it by walking the graph.

---

## Architecture

```
                ┌──────────────── INGESTION (per document) ────────────────┐
 .txt/.md/.pdf → │ load → chunk → embed chunks ─────────────► Postgres "chunks" (pgvector) │
                │            └─► LLM extracts entities + relationships ─► "extractions"  │
                │                  └─► merge into knowledge graph ─► "entities" + "relationships"
                │                        └─► embed entities ─► entities.embedding (pgvector)
                └───────────────────────────────────────────────────────────┘
  (optional)   Louvain communities → LLM writes a report per community ─► "communities" (pgvector)

                ┌──────────────────── QUERY ────────────────────────────────┐
 question ─────►│ vector : top-k similar chunks                            │
                │ graph  : 1. entry entities (name match + entity vectors) │
                │          2. shortest paths between them (multi-hop)      │──► LLM answer
                │          3. strongest neighbouring relationships         │    with citations
                │          4. chunks those entities/relations came from    │    + evidence
                │             (+ vector chunks), re-ranked                 │
                │ global : most relevant community reports                 │
                └───────────────────────────────────────────────────────────┘
```

| Layer | Tech |
|---|---|
| Backend API | FastAPI (Python 3.13, managed by `uv`) |
| Embeddings | FastEmbed `BAAI/bge-small-en-v1.5`. Runs locally on CPU, no API key |
| Database | PostgreSQL 17 + pgvector 0.8 (HNSW indexes, cosine distance `<=>`) holds **all** data |
| Knowledge graph | Stored in the `entities` / `relationships` tables, traversed in memory with NetworkX |
| Communities | Louvain clustering + LLM summaries |
| LLM | Any OpenAI-compatible API (Groq, Ollama, OpenAI, Gemini, OpenRouter…) or Claude |
| Frontend | Next.js 16 (App Router) + Tailwind + react-force-graph-2d |

### Backend files (`backend/app/`)

| File | What it does |
|---|---|
| `config.py` | All settings (read from `backend/.env`) |
| `llm.py` | Provider-agnostic LLM client + robust JSON parsing |
| `embeddings.py` | Local embedding model (separate query/passage embeddings) |
| `chunking.py` | File loading (txt/md/pdf) + sentence-aware overlapping chunks |
| `extraction.py` | The entity/relationship extraction prompt + output cleaning |
| `db.py` | PostgreSQL connection pool + table definitions (the schema) |
| `graph_store.py` | Knowledge graph, entity resolution, paths, neighbourhoods (load/save via Postgres) |
| `vector_store.py` | pgvector similarity search over chunks, entities, communities |
| `communities.py` | Community detection + community reports |
| `query.py` | The three retrieval strategies + answer prompt |
| `services.py` | Ingestion pipeline, document registry, background queue |
| `main.py` | HTTP API (interactive docs at `/docs`) |

---

## Hosting it online

Backend + database on **Render**, frontend on **Vercel**: see **[DEPLOY.md](DEPLOY.md)**
(`render.yaml` sets up the Render side; the app is protected by an access key).

## Run with Docker (easiest)

Prerequisites: Docker with Compose, and `backend/.env` filled in (see step 1 below).

```bash
docker compose up --build -d     # build + start db, backend and frontend (first build takes a few minutes)
```

Open http://localhost:3000 (API docs: http://localhost:8000/docs).

| Command | What it does |
|---|---|
| `docker compose up -d` | Start the app (no rebuild) |
| `docker compose up --build -d` | Rebuild after changing code, then start |
| `docker compose logs -f backend` | Watch backend logs (ingestion progress, errors) |
| `docker compose down` | Stop the app (data is kept) |
| `docker compose down -v` | Stop **and delete all data** (removes the database volume) |

### The database (connect with DBeaver)

All data lives in PostgreSQL (with the pgvector extension) in the `graphrag-db` container, stored in the
Docker volume `pgdata`, so it survives restarts and rebuilds. While the stack is up you can connect from your machine:

| Setting | Value |
|---|---|
| Host | `localhost` |
| Port | `5434` (5432/5433 are used by other Postgres containers on this machine) |
| Database | `graphrag` (`graphrag_test` is a separate database used by the tests) |
| User / password | `graphrag` / `graphrag` |

| Table | Contents |
|---|---|
| `documents` | Uploaded documents: filename, status, counts, full text |
| `chunks` | Text chunks + `embedding vector(384)` |
| `extractions` | Raw LLM output per chunk (entities/relationships as JSONB) |
| `entities` | Graph nodes + `embedding vector(384)` of "name (TYPE): description" |
| `relationships` | Graph edges `source -[relation]-> target` |
| `communities` | Entity clusters, LLM report, `embedding vector(384)` |

Example query (the 5 chunks most similar to a given chunk):
```sql
SELECT id, left(content, 80), 1 - (embedding <=> (SELECT embedding FROM chunks LIMIT 1)) AS similarity
FROM chunks ORDER BY embedding <=> (SELECT embedding FROM chunks LIMIT 1) LIMIT 5;
```

The backend creates the tables on startup. The embedding model is baked into the backend image.
After editing `backend/.env`, run `docker compose up -d` again so the backend picks up the change.

---

## Setup (without Docker, for development)

Prerequisites: [uv](https://docs.astral.sh/uv/) and Node.js 20+.

### 1. Configure the LLM

```bash
cd backend
cp .env.example .env
# edit .env and uncomment ONE provider block (Groq, Ollama, Gemini, OpenAI or Claude)
```

### 2. Start the database and the backend

```bash
docker compose up -d db          # just PostgreSQL + pgvector, on localhost:5434
cd backend
uv sync
uv run uvicorn app.main:app --reload --port 8000
uv run pytest -q                 # tests use the separate graphrag_test database
```

The first start downloads the embedding model (~130 MB, one time only). API docs: http://localhost:8000/docs

### 3. Start the frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:3000

### 4. Try it

1. **Documents** page: click **Load sample documents** (4 fictional, interlinked articles) or upload your own.
2. **Knowledge Graph** page: explore entities, click nodes, use **How are they connected?**, and click **Build communities**.
3. **Ask** page: try the suggested questions. Switch to **Compare** to see GraphRAG and plain vector RAG side by side.

If the LLM provider has a temporary problem (rate limit, out of credits), the affected document shows
"N of M chunks failed extraction" or `failed`. Fix the cause, then click the **Retry** icon on that row.
Only the failed chunks are sent to the LLM again; chunks that already worked are reused.

### Run the tests

```bash
cd backend
uv run pytest -q
```

The tests use a fake LLM, so they need no API key.

---

## Key concepts (what to explain in a viva or interview)

- **Why GraphRAG?** Vector search only finds chunks that *look like* the question. Multi-hop questions
  (A→B→C spread over different documents) need explicit relationships, so we build a graph.
- **Entity resolution.** "Microsoft Corporation", "Microsoft" and "the Microsoft Corp." become one node
  (`entity_key`), and "Okafor" maps to "Amara Okafor" when that is unambiguous within the document.
- **Local search (graph mode).** Entry entities → paths between them → neighbourhood → source chunks.
  The LLM sees structured facts *and* the original text, and cites `[S1]`, `[S2]`…
- **Global search.** Communities summarise whole regions of the graph, so the system can answer
  "what are the main themes?" questions that no single chunk can answer.
- **Extraction cache.** Raw LLM extractions are stored per document. Deleting a document rebuilds the
  graph from the cache without spending any LLM calls.

## Ideas for extending it

- Store the graph in **Neo4j** and let the LLM write Cypher queries
- LLM-based entity resolution (merging near-duplicate entities using embeddings + an LLM check)
- Stream answers token-by-token (Server-Sent Events)
- Hierarchical communities (Leiden) with map-reduce global search, as in Microsoft GraphRAG
- An evaluation set that compares vector RAG and GraphRAG accuracy on multi-hop questions
