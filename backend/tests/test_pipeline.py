"""End-to-end tests with a fake LLM, so they run without any API key.

The fake LLM "extracts" a fixed set of entities/relationships whenever their
names appear in a chunk, which lets us verify chunking, graph building, entity
resolution, multi-hop path finding, the query engine and the HTTP API.
"""

import json
import os

import psycopg
import pytest
from fastapi.testclient import TestClient

from app import main
from app.chunking import chunk_text
from app.config import Settings
from app.db import Database
from app.chunking import load_text
from app.communities import build_reports
from app.graph_store import KnowledgeGraph, entity_key
from app.llm import LLMError, OpenAICompatibleLLM
from app.query import ANSWER_SYSTEM
from app.security import RateLimiter
from app.services import Services

ENTITIES = {
    "Amara Okafor": "PERSON", "Helix Biotech": "ORGANIZATION", "Northwind Ventures": "ORGANIZATION",
    "Clara Jensen": "PERSON", "Quantis Robotics": "ORGANIZATION", "Marcus Bell": "PERSON",
    "Lumen AI": "ORGANIZATION", "Sofia Reyes": "PERSON", "Open Genome Initiative": "EVENT",
    "Orla Finch": "PERSON", "Tidewater Labs": "ORGANIZATION",
}
RELATIONS = [
    ("Amara Okafor", "FOUNDED", "Helix Biotech"),
    ("Northwind Ventures", "INVESTED_IN", "Helix Biotech"),
    ("Northwind Ventures", "INVESTED_IN", "Quantis Robotics"),
    ("Clara Jensen", "WORKS_FOR", "Northwind Ventures"),
    ("Quantis Robotics", "ACQUIRED", "Lumen AI"),
    ("Sofia Reyes", "FOUNDED", "Lumen AI"),
    ("Marcus Bell", "CEO_OF", "Quantis Robotics"),
    ("Orla Finch", "FOUNDED", "Tidewater Labs"),
]


class FakeLLM:
    def __init__(self):
        self.prompts = []
        self.flaky_down = False  # simulates a temporary outage (e.g. out of credits) for "FLAKY" chunks
        self.reports_down = False  # same, for community reports

    def complete(self, system, prompt, *, json_mode=False, max_tokens=4096, model=None):
        self.prompts.append((system, prompt))
        # failure modes used by the regression tests
        if "PROVIDER_DOWN" in prompt:
            raise LLMError("LLM provider error 401: invalid key - check LLM_API_KEY in backend/.env")
        if "UNEXPECTED_CRASH" in prompt:
            raise RuntimeError("something unexpected")
        if "FLAKY" in prompt and self.flaky_down:
            raise LLMError("LLM provider error 402: out of credits")
        if "BREAK_EXTRACTION" in prompt:
            raise ValueError("simulated extraction failure")
        if system == ANSWER_SYSTEM:
            return "FAKE ANSWER [S1]"
        if "community in a knowledge graph" in prompt:
            if self.reports_down:
                raise LLMError("LLM provider error 402: out of credits")
            return json.dumps({"title": "Test community", "summary": "A summary.", "findings": ["One."]})
        text = prompt.split('Text:\n"""', 1)[-1]
        ents = [{"name": n, "type": t, "description": f"{n} is mentioned."} for n, t in ENTITIES.items() if n in text]
        rels = [
            {"source": s, "target": t, "relation": r, "description": f"{s} {r} {t}", "strength": 8}
            for s, r, t in RELATIONS if s in text and t in text
        ]
        return "```json\n" + json.dumps({"entities": ents, "relationships": rels}) + "\n```"


# A separate database (created by db/init/01-create-test-db.sql) so tests never touch real data.
TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql://graphrag:graphrag@localhost:5434/graphrag_test"
)


@pytest.fixture(scope="module")
def client():
    settings = Settings(database_url=TEST_DATABASE_URL, llm_provider="openai", llm_model="fake",
                        chunk_size=600, chunk_overlap=100,
                        # limits are covered by their own test; the rest of the suite runs unthrottled
                        rate_limit_queries_per_minute=0, rate_limit_uploads_per_minute=0, app_access_key="")
    try:
        db = Database(settings.database_url, settings.embedding_dim)
    except psycopg.OperationalError:
        pytest.skip("Test database not reachable - start it with: docker compose up -d db")
    db.drop_all()  # start every run from empty tables
    db.init_schema()
    main.services = Services(settings, llm=FakeLLM(), db=db)
    with TestClient(main.app) as c:
        yield c
    main.services = None


def wait_for_queue():
    main.services.queue.submit(lambda: None).result(timeout=120)


# ---------------------------------------------------------------- unit tests
def test_entity_key_normalisation():
    assert entity_key("The OpenAI, Inc.") == "openai"
    assert entity_key("Microsoft Corporation") == "microsoft"
    assert entity_key("  Satya   Nadella ") == "satya nadella"


def test_chunking_overlap_and_coverage():
    text = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(200))
    chunks = chunk_text("d1", text, chunk_size=500, overlap=100)
    assert len(chunks) > 5
    assert all(len(c.text) <= 600 for c in chunks)
    assert "Sentence number 199" in chunks[-1].text
    # consecutive chunks share some text (overlap)
    assert chunks[0].text[-40:].split()[-1] in chunks[1].text


def test_short_name_resolution():
    kg = KnowledgeGraph()
    ex = {"entities": [{"name": "Amara Okafor", "type": "PERSON", "description": "CEO."},
                       {"name": "Okafor", "type": "PERSON", "description": "Geneticist."}],
          "relationships": []}
    kg.add_document("d", [("d:0", ex)])
    assert list(kg.g.nodes) == ["amara okafor"]
    assert "Okafor" in kg.g.nodes["amara okafor"]["aliases"]


def test_honorifics_merge_into_one_entity():
    kg = KnowledgeGraph()
    a = {"entities": [{"name": "Dr. Amara Okafor", "type": "PERSON", "description": "Geneticist."}], "relationships": []}
    b = {"entities": [{"name": "Amara Okafor", "type": "PERSON", "description": "CEO."}], "relationships": []}
    kg.add_document("d1", [("d1:0", a)])
    kg.add_document("d2", [("d2:0", b)])
    assert list(kg.g.nodes) == ["amara okafor"]
    assert kg.g.nodes["amara okafor"]["name"] == "Amara Okafor"


def test_acronym_resolution_both_orders():
    full = {"name": "Massachusetts Institute of Technology", "type": "ORGANIZATION", "description": "A university."}
    short = {"name": "MIT", "type": "ORGANIZATION", "description": "Where she studied."}
    rel = {"source": "Sofia Reyes", "target": "MIT", "relation": "STUDIED_AT", "description": "", "strength": 7}
    person = {"name": "Sofia Reyes", "type": "PERSON", "description": ""}

    # full name first, acronym later
    kg = KnowledgeGraph()
    kg.add_document("d1", [("d1:0", {"entities": [full], "relationships": []})])
    kg.add_document("d2", [("d2:0", {"entities": [short, person], "relationships": [rel]})])
    assert "mit" not in kg.g and kg.g.has_edge("sofia reyes", "massachusetts institute of technology")

    # acronym first, full name later -> nodes are merged, edge is kept
    kg = KnowledgeGraph()
    kg.add_document("d1", [("d1:0", {"entities": [short, person], "relationships": [rel]})])
    kg.add_document("d2", [("d2:0", {"entities": [full], "relationships": []})])
    assert "mit" not in kg.g
    node = kg.g.nodes["massachusetts institute of technology"]
    assert "MIT" in node["aliases"] and set(node["doc_ids"]) == {"d1", "d2"}
    assert kg.g.has_edge("sofia reyes", "massachusetts institute of technology")


def test_bad_pdf_is_a_clear_value_error():
    with pytest.raises(ValueError, match="Could not read PDF"):
        load_text("broken.pdf", b"%PDF-1.7 this is not really a pdf")


def test_binary_file_renamed_to_txt_is_rejected():
    with pytest.raises(ValueError, match="does not look like a text file"):
        load_text("photo.txt", bytes(range(256)) * 20)


def test_windows_1252_and_bom_text_files_are_decoded():
    assert load_text("old.txt", "Café résumé".encode("cp1252")) == "Café résumé"
    assert load_text("bom.md", "﻿Hello".encode("utf-8")) == "Hello"


def test_chunker_never_hangs_and_respects_size():
    long_run = "x" * 2600  # one "sentence" with no punctuation, longer than a chunk
    for overlap in (100, 500, 900):  # 500/900 >= chunk_size used to loop forever
        chunks = chunk_text("d", "Intro sentence here. " + long_run, chunk_size=500, overlap=overlap)
        assert chunks and all(len(c.text) <= 500 for c in chunks)
        assert chunks[0].text == "Intro sentence here."  # pending text is flushed, not glued on


def test_settings_reject_overlap_not_smaller_than_size():
    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        Settings(chunk_size=500, chunk_overlap=500)


def test_provider_errors_become_llm_errors():
    llm = OpenAICompatibleLLM(Settings(llm_base_url="http://127.0.0.1:9/v1", llm_model="x", llm_api_key="k"))
    llm.client = llm.client.with_options(max_retries=0, timeout=3)
    with pytest.raises(LLMError, match="Could not reach the LLM provider"):
        llm.complete("system", "hello")


# ---------------------------------------------------------------- API / pipeline
def test_health(client):
    r = client.get("/api/health").json()
    assert r["status"] == "ok" and r["llm_configured"] is True


def test_ingest_samples_builds_graph(client):
    r = client.post("/api/samples/load")
    assert r.status_code == 202 and len(r.json()["documents"]) == 4
    wait_for_queue()
    docs = client.get("/api/documents").json()
    assert all(d["status"] == "ready" for d in docs), docs
    stats = client.get("/api/stats").json()
    assert stats["entities"] >= 8 and stats["relationships"] >= 6 and stats["chunks"] >= 4
    # Helix Biotech is mentioned in several documents -> one merged node
    helix = client.get("/api/entities/helix biotech").json()
    assert len(helix["documents"]) >= 3


def test_everything_persists_in_postgres(client):
    """A fresh graph/registry loaded from the database sees exactly what was ingested."""
    sv = main.services
    reloaded = KnowledgeGraph(sv.db)
    assert set(reloaded.g.nodes) == set(sv.kg.g.nodes)
    assert reloaded.g.number_of_edges() == sv.kg.g.number_of_edges()
    with sv.db.connection() as conn:
        counts = conn.execute(
            """SELECT (SELECT count(*) FROM documents) AS docs, (SELECT count(*) FROM chunks) AS chunks,
                      (SELECT count(*) FROM extractions) AS extractions,
                      (SELECT count(*) FROM entities WHERE embedding IS NULL) AS unembedded"""
        ).fetchone()
    assert counts["docs"] == 4 and counts["chunks"] == counts["extractions"] > 0
    assert counts["unembedded"] == 0  # every entity has a vector for semantic search


def test_multi_hop_path_across_documents(client):
    r = client.get("/api/graph/path", params={"source": "Sofia Reyes", "target": "Northwind Ventures"}).json()
    names = [n["name"] for n in r["paths"][0]["nodes"]]
    assert names == ["Sofia Reyes", "Lumen AI", "Quantis Robotics", "Northwind Ventures"]


def test_graph_query_uses_paths_and_sources(client):
    r = client.post("/api/query", json={"question": "How is Sofia Reyes connected to Northwind Ventures?",
                                        "mode": "graph"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "FAKE ANSWER [S1]"
    assert any("Lumen AI" in p for p in body["paths"])
    assert body["sources"] and body["relationships"]


def test_follow_up_question_retrieves_using_previous_turn(client):
    history = [{"role": "user", "content": "Who is Marcus Bell?"},
               {"role": "assistant", "content": "Marcus Bell is the CEO of Quantis Robotics."}]
    body = client.post("/api/query", json={"question": "Which companies did his firm acquire?",
                                           "mode": "graph", "history": history}).json()
    # the follow-up names nobody; retrieval must still land on Marcus Bell's part of the graph
    assert "marcus bell" in [e["id"] for e in body["entities"]], body["entities"]


def test_vector_query(client):
    body = client.post("/api/query", json={"question": "What does Lumen AI build?", "mode": "vector"}).json()
    assert body["sources"] and body["sources"][0]["doc_name"].endswith(".md")


def test_global_query_requires_communities_then_works(client):
    r = client.post("/api/query", json={"question": "What are the main themes?", "mode": "global"})
    assert r.status_code == 400
    assert client.post("/api/communities/build").status_code == 202
    wait_for_queue()
    comms = client.get("/api/communities").json()
    assert comms["status"]["status"] == "done" and comms["communities"]
    r = client.post("/api/query", json={"question": "What are the main themes?", "mode": "global"})
    assert r.status_code == 200 and r.json()["communities"]


def test_graph_endpoint_and_filters(client):
    g = client.get("/api/graph", params={"types": "PERSON"}).json()
    assert g["nodes"] and all(n["type"] == "PERSON" for n in g["nodes"])
    hits = client.get("/api/entities", params={"q": "quantis"}).json()
    assert hits[0]["name"] == "Quantis Robotics"


ORIGIN = {"Origin": "http://localhost:3000"}


def test_llm_failure_is_readable_and_keeps_cors(client):
    r = client.post("/api/query", json={"question": "PROVIDER_DOWN who is Clara Jensen?", "mode": "graph"}, headers=ORIGIN)
    assert r.status_code == 502 and "LLM_API_KEY" in r.json()["detail"]
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_unexpected_crash_is_json_500_with_cors(client):
    r = client.post("/api/query", json={"question": "UNEXPECTED_CRASH", "mode": "vector"}, headers=ORIGIN)
    assert r.status_code == 500 and "RuntimeError" in r.json()["detail"]
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_failed_document_does_not_feed_answers(client):
    doc = client.post("/api/documents/text", json={
        "title": "broken", "text": "BREAK_EXTRACTION. The Zebra Quokka Consortium studies striped marsupials."}).json()
    wait_for_queue()
    status = client.get(f"/api/documents/{doc['id']}").json()
    assert status["status"] == "failed" and status["chunks"] == 0
    with main.services.db.connection() as conn:
        left = conn.execute("SELECT count(*) AS n FROM chunks WHERE doc_id = %s", (doc["id"],)).fetchone()["n"]
    assert left == 0
    body = client.post("/api/query", json={"question": "Zebra Quokka Consortium marsupials", "mode": "vector"}).json()
    assert all(s["doc_id"] != doc["id"] for s in body["sources"])
    client.delete(f"/api/documents/{doc['id']}")
    wait_for_queue()


def test_nul_only_file_is_rejected(client):
    r = client.post("/api/documents", files={"files": ("nul.txt", b"\x00" * 50, "text/plain")})
    assert r.status_code == 400 and "does not look like a text file" in r.json()["detail"]


def test_duplicate_upload_and_limits_are_rejected(client):
    sample = (main.SAMPLES_DIR / "01_helix_biotech.md").read_bytes()
    r = client.post("/api/documents", files={"files": ("copy_of_helix.md", sample, "text/markdown")})
    assert r.status_code == 400 and "same content" in r.json()["detail"]
    big = b"a" * (main.services.settings.max_upload_mb * 1024 * 1024 + 1)
    r = client.post("/api/documents", files={"files": ("big.txt", big, "text/plain")})
    assert r.status_code == 400 and "upload limit" in r.json()["detail"]
    assert client.get("/api/graph", params={"limit": -1}).status_code == 422
    assert client.get("/api/entities", params={"q": "a", "limit": -5}).status_code == 422
    same = client.get("/api/graph/path", params={"source": "helix biotech", "target": "Helix Biotech"})
    assert same.status_code == 400


def test_delete_document_rebuilds_graph(client):
    docs = client.get("/api/documents").json()
    quantis_doc = next(d for d in docs if "quantis" in d["filename"])
    helix_community = client.get("/api/entities/helix biotech").json()["community"]
    assert helix_community is not None  # communities were built by an earlier test
    assert client.delete(f"/api/documents/{quantis_doc['id']}").status_code == 202
    wait_for_queue()
    # Lumen AI / Sofia Reyes only appeared in the deleted document
    assert client.get("/api/entities/lumen ai").status_code == 404
    assert client.get("/api/entities/helix biotech").status_code == 200
    assert len(client.get("/api/documents").json()) == 3
    # community assignments survive the rebuild (colours + community filter keep working)
    assert client.get("/api/entities/helix biotech").json()["community"] == helix_community
    nodes = client.get("/api/graph", params={"community": helix_community}).json()["nodes"]
    assert any(n["id"] == "helix biotech" for n in nodes)


def _extraction_calls(llm):
    return sum(1 for system, _ in llm.prompts if system != ANSWER_SYSTEM)


def test_retry_reextracts_only_failed_chunks(client):
    llm = main.services.llm
    first = "Orla Finch is a marine biologist who studies kelp forests along the northern coast. " * 14
    second = "FLAKY. Tidewater Labs builds ocean sensors. Orla Finch founded Tidewater Labs in a harbour town. " * 5
    llm.flaky_down = True
    try:
        doc = client.post("/api/documents/text", json={"title": "tidewater", "text": first + "\n\n" + second}).json()
        wait_for_queue()
    finally:
        llm.flaky_down = False
    partial = client.get(f"/api/documents/{doc['id']}").json()
    assert partial["status"] == "ready" and "chunks failed extraction" in partial["error"]
    failed_chunks = int(partial["error"].split(" of ")[0])
    assert 0 < failed_chunks < partial["chunks"]
    assert client.get("/api/entities/tidewater labs").status_code == 404

    calls_before = _extraction_calls(llm)
    r = client.post(f"/api/documents/{doc['id']}/retry")
    assert r.status_code == 202 and r.json()["status"] == "queued"
    wait_for_queue()
    fixed = client.get(f"/api/documents/{doc['id']}").json()
    assert fixed["status"] == "ready" and fixed["error"] is None
    assert _extraction_calls(llm) - calls_before == failed_chunks  # successful chunks were reused
    assert client.get("/api/entities/tidewater labs").status_code == 200

    # merging the retried document must not double-count: a from-scratch rebuild gives the same graph
    stats = client.get("/api/stats").json()
    client.post("/api/graph/rebuild")
    wait_for_queue()
    rebuilt = client.get("/api/stats").json()
    assert (rebuilt["entities"], rebuilt["relationships"]) == (stats["entities"], stats["relationships"])

    # a healthy document can't be retried, an unknown one is 404
    assert client.post(f"/api/documents/{doc['id']}/retry").status_code == 409
    assert client.post("/api/documents/nope/retry").status_code == 404
    client.delete(f"/api/documents/{doc['id']}")
    wait_for_queue()


def test_retry_of_fully_failed_document(client):
    llm = main.services.llm
    llm.flaky_down = True
    try:
        doc = client.post("/api/documents/text", json={
            "title": "all-flaky", "text": "FLAKY. Tidewater Labs was visited by Orla Finch last spring."}).json()
        wait_for_queue()
    finally:
        llm.flaky_down = False
    assert client.get(f"/api/documents/{doc['id']}").json()["status"] == "failed"
    assert client.post(f"/api/documents/{doc['id']}/retry").status_code == 202
    wait_for_queue()
    after = client.get(f"/api/documents/{doc['id']}").json()
    assert after["status"] == "ready" and after["chunks"] == 1 and after["error"] is None
    client.delete(f"/api/documents/{doc['id']}")
    wait_for_queue()


def test_failed_community_build_keeps_previous_assignment():
    kg = KnowledgeGraph()
    ents = [{"name": n, "type": "PERSON", "description": ""} for n in ("Ann Lee", "Bo Chen", "Cy Diaz", "Di Eze")]
    rels = [{"source": a, "target": b, "relation": "KNOWS", "description": "", "strength": 5}
            for a, b in (("Ann Lee", "Bo Chen"), ("Bo Chen", "Cy Diaz"), ("Cy Diaz", "Ann Lee"), ("Di Eze", "Ann Lee"))]
    kg.add_document("d1", [("d1:0", {"entities": ents, "relationships": rels})])
    for _, n in kg.g.nodes(data=True):
        n["community"] = 7  # an earlier, working build
    llm = FakeLLM()
    llm.reports_down = True
    with pytest.raises(RuntimeError, match="previous communities were kept"):
        build_reports(kg, llm, min_size=1)
    assert all(n["community"] == 7 for _, n in kg.g.nodes(data=True))


def test_entity_search_skips_unrelated_semantic_matches(client):
    assert client.get("/api/entities", params={"q": "zzqx qqzz"}).json() == []
    assert client.get("/api/graph/path", params={"source": "", "target": "Helix Biotech"}).status_code == 422


def test_access_key_protects_the_api(client):
    settings = main.services.settings
    settings.app_access_key = "test-only-key"
    try:
        health = client.get("/api/health")
        assert health.status_code == 200 and health.json()["auth_required"] is True  # health stays open
        r = client.get("/api/documents", headers=ORIGIN)
        assert r.status_code == 401 and "access-control-allow-origin" in r.headers  # readable by the browser
        assert client.get("/api/documents", headers={"X-Access-Key": "wrong"}).status_code == 401
        assert client.get("/api/documents", headers={"X-Access-Key": "test-only-key"}).status_code == 200
        preflight = client.options("/api/documents", headers={**ORIGIN, "Access-Control-Request-Method": "GET",
                                                              "Access-Control-Request-Headers": "x-access-key"})
        assert preflight.status_code == 200  # CORS preflight never needs the key
    finally:
        settings.app_access_key = ""


def test_rate_limit_on_llm_endpoints(client):
    original = main.limiters["query"]
    main.limiters["query"] = RateLimiter(2)
    try:
        ask = lambda ip: client.post("/api/query", json={"question": "Who is Clara Jensen?", "mode": "vector"},
                                     headers={"X-Forwarded-For": ip})
        assert ask("1.1.1.1").status_code == 200 and ask("1.1.1.1").status_code == 200
        limited = ask("1.1.1.1")
        assert limited.status_code == 429 and int(limited.headers["Retry-After"]) > 0
        assert ask("2.2.2.2").status_code == 200  # limits are per client
        assert client.get("/api/stats", headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 200  # reads aren't limited
    finally:
        main.limiters["query"] = original
