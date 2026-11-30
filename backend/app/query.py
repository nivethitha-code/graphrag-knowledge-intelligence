"""Answering questions. Three retrieval strategies, so you can compare them:

* vector - classic RAG: embed the question, take the most similar chunks.
* graph  - GraphRAG "local search": find the entities the question is about,
           walk the knowledge graph around them (neighbours + paths between
           them), pull in the chunks those entities/relationships came from,
           and give the LLM the entities, relationships and text together.
           This is what makes multi-hop, cross-document questions work.
* global - GraphRAG "global search": answer from community reports, good for
           "what are the main themes / who are the key players" questions.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Callable

from .communities import report_text
from .config import Settings
from .embeddings import Embedder
from .graph_store import KnowledgeGraph
from .llm import LLMClient
from .vector_store import Hit, VectorStore

ANSWER_SYSTEM = """You are a knowledge intelligence assistant. You answer questions using ONLY the provided context,
which may contain knowledge-graph entities, relationships, connection paths, community reports and source excerpts.

Guidelines:
- Cite the source excerpts you rely on with their ids, e.g. [S1] or [S2][S4]. Community reports are cited as [C<id>].
- When the answer needs facts from several sources, connect them explicitly step by step
  (e.g. "X founded Y [S1], and Y was later acquired by Z [S3], so ...").
- If the context does not contain the answer, say so clearly instead of guessing.
- Use Markdown (short paragraphs, bullet lists) for readability."""


@dataclass
class QueryEngine:
    settings: Settings
    llm: LLMClient | None
    embedder: Embedder
    vectors: VectorStore
    kg: KnowledgeGraph
    load_communities: Callable[[], list[dict]]
    doc_name: Callable[[str], str]

    # ---------------------------------------------------------------- public API
    def ask(self, question: str, mode: str = "graph", history: list[dict] | None = None) -> dict:
        if self.llm is None:
            raise RuntimeError("LLM is not configured. Set LLM_PROVIDER / LLM_MODEL / LLM_API_KEY in backend/.env")
        # A follow-up such as "which city is her company in?" names nothing by itself, so retrieval
        # also looks at the previous user question (the LLM still answers only the current one).
        previous = next((t["content"] for t in reversed(history or []) if t["role"] == "user"), "")
        search_text = f"{previous[:500]}\n{question}" if previous else question
        q_emb = self.embedder.embed_query(search_text)
        if mode == "vector":
            ctx = self._vector_context(q_emb)
        elif mode == "global":
            ctx = self._global_context(q_emb)
        else:
            ctx = self._graph_context(search_text, q_emb)
            if not ctx["entities"]:  # nothing in the graph matched - fall back to plain vector RAG
                ctx = self._vector_context(q_emb)
                ctx["note"] = "No matching entities found in the graph; fell back to vector search."

        prompt = self._build_prompt(question, ctx, history or [])
        answer = self.llm.complete(ANSWER_SYSTEM, prompt, max_tokens=2500)
        return {"answer": answer, "mode": mode, **{k: v for k, v in ctx.items() if k != "context_text"}}

    # ---------------------------------------------------------------- strategies
    def _sources(self, hits: list[Hit]) -> list[dict]:
        return [
            {
                "id": f"S{i + 1}",
                "chunk_id": h.id,
                "doc_id": h.metadata.get("doc_id"),
                "doc_name": self.doc_name(h.metadata.get("doc_id", "")),
                "text": h.text,
                "similarity": round(h.similarity, 3),
            }
            for i, h in enumerate(hits)
        ]

    @staticmethod
    def _sources_text(sources: list[dict]) -> str:
        return "\n\n".join(f"[{s['id']}] (from: {s['doc_name']})\n{s['text']}" for s in sources)

    def _vector_context(self, q_emb) -> dict:
        hits = self.vectors.search_chunks(q_emb, self.settings.top_k_chunks)
        sources = self._sources(hits)
        return {
            "sources": sources, "entities": [], "relationships": [], "paths": [], "communities": [],
            "context_text": "## Source excerpts\n" + self._sources_text(sources),
        }

    def _graph_context(self, question: str, q_emb) -> dict:
        kg, s = self.kg, self.settings
        with kg.lock:
            # 1) Entry points: entities literally named in the question + semantically similar ones
            named = kg.find_by_name(question)[:6]
            similar = [
                h.id for h in self.vectors.search_entities(q_emb, s.top_k_entities)
                if h.similarity >= s.entity_similarity_threshold and h.id in kg.g
            ]
            seeds = list(dict.fromkeys(named + similar))
            if not seeds:
                return {"entities": []}

            # 2) Multi-hop: shortest paths between the entities the question mentions
            path_anchor = named if len(named) >= 2 else seeds[:3]
            paths, path_edges = [], {}
            for a, b in list(combinations(path_anchor[:4], 2))[:6]:
                for p in kg.shortest_paths(a, b, max_paths=2, cutoff=4):
                    paths.append([kg.g.nodes[k]["name"] for k in p])
                    for u, v in zip(p, p[1:]):
                        for e in kg.edges_between(u, v):
                            path_edges[(e["source"], e["target"], e["relation"])] = e

            # 3) Neighbourhood expansion: strongest relationships around each seed
            seed_set = set(seeds)
            rels: dict[tuple, dict] = {}
            for k in seeds:
                for e in kg.edges_of(k)[:10]:
                    rels[(e["source"], e["target"], e["relation"])] = e

            def rel_score(key_e):
                key, e = key_e
                score = e["weight"]
                if e["source"] in seed_set and e["target"] in seed_set:
                    score += 10
                if key in path_edges:
                    score += 15
                return score

            rels.update(path_edges)
            ranked_rels = [e for _, e in sorted(rels.items(), key=rel_score, reverse=True)][: s.max_context_relationships]

            # 4) Entities in context = seeds first, then the neighbours that appear in relationships
            entity_keys = list(seeds)
            for e in ranked_rels:
                for k in (e["source"], e["target"]):
                    if k not in entity_keys:
                        entity_keys.append(k)
            entity_keys = entity_keys[:25]
            entities = [kg.node_summary(k) for k in entity_keys]

            # 5) Text units: chunks the seed entities / path relationships were extracted from
            mention_count: dict[str, int] = {}
            for k in seeds:
                for cid in kg.g.nodes[k]["chunk_ids"]:
                    mention_count[cid] = mention_count.get(cid, 0) + 1
            path_chunks = {cid for e in path_edges.values() for cid in e["chunk_ids"]}
            for cid in path_chunks:
                mention_count[cid] = mention_count.get(cid, 0) + 2

            communities = sorted({kg.g.nodes[k].get("community") for k in seeds[:4]} - {None})

        candidates = sorted(mention_count, key=mention_count.get, reverse=True)[:40]
        graph_hits = self.vectors.get_chunks(candidates, query_embedding=q_emb)
        vector_hits = self.vectors.search_chunks(q_emb, s.top_k_chunks)
        scored: dict[str, tuple[float, Hit]] = {}
        for h in graph_hits:
            scored[h.id] = (h.similarity + 0.05 * mention_count.get(h.id, 0) + (0.15 if h.id in path_chunks else 0), h)
        for h in vector_hits:
            if h.id not in scored or scored[h.id][0] < h.similarity:
                scored[h.id] = (max(h.similarity, scored.get(h.id, (0, h))[0]), h)
        top_hits = [h for _, h in sorted(scored.values(), key=lambda x: -x[0])][: s.top_k_chunks + 2]
        sources = self._sources(top_hits)

        reports = {r["id"]: r for r in self.load_communities()}
        comm = [reports[c] for c in communities if c in reports][:2]

        # ---- assemble context text
        parts = ["## Entities"]
        parts += [f"- {e['name']} ({e['type']}): {e['description']}" for e in entities]
        parts.append("\n## Relationships")
        parts += [
            f"- {e['source_name']} -[{e['relation']}]-> {e['target_name']}: {e['description']}"
            f" (documents: {', '.join(self.doc_name(d) for d in e['doc_ids'])})"
            for e in ranked_rels
        ]
        if paths:
            parts.append("\n## Connection paths between the entities in the question")
            parts += [f"- {' — '.join(p)}" for p in paths]
        if comm:
            parts.append("\n## Community reports")
            parts += [f"[C{r['id']}] {report_text(r)}" for r in comm]
        parts.append("\n## Source excerpts")
        parts.append(self._sources_text(sources))

        return {
            "entities": entities,
            "relationships": ranked_rels,
            "paths": paths,
            "sources": sources,
            "communities": [{"id": r["id"], "title": r["title"]} for r in comm],
            "seed_entities": seeds,
            "context_text": "\n".join(parts),
        }

    def _global_context(self, q_emb) -> dict:
        reports = self.load_communities()
        if not reports:
            raise ValueError("No community reports yet. Click 'Build communities' on the Graph page first.")
        if len(reports) > 8:
            ids = {int(h.id) for h in self.vectors.search_communities(q_emb, 8)}
            reports = [r for r in reports if r["id"] in ids] or reports[:8]
        return {
            "sources": [], "entities": [], "relationships": [], "paths": [],
            "communities": [{"id": r["id"], "title": r["title"], "summary": r["summary"]} for r in reports],
            "context_text": "## Community reports\n" + "\n\n".join(f"[C{r['id']}] {report_text(r)}" for r in reports),
        }

    # ---------------------------------------------------------------- prompt
    @staticmethod
    def _build_prompt(question: str, ctx: dict, history: list[dict]) -> str:
        convo = ""
        if history:
            turns = "\n".join(f"{m['role'].upper()}: {m['content'][:800]}" for m in history[-6:])
            convo = f"Conversation so far (for resolving follow-up questions):\n{turns}\n\n"
        return f"{convo}# Context\n{ctx['context_text']}\n\n# Question\n{question}"
