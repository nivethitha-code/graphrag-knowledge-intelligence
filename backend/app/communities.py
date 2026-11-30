"""Community detection + community reports (the "global" part of GraphRAG).

1. Louvain clustering groups densely connected entities into communities
   (e.g. "the OpenAI / Microsoft partnership cluster").
2. For each community the LLM writes a short report (title, summary, key findings).
3. Reports are embedded so "big picture" questions ("What are the main themes?")
   can be answered from them instead of from individual chunks.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import networkx as nx

from .graph_store import KnowledgeGraph
from .llm import LLMClient, parse_json

log = logging.getLogger(__name__)

REPORT_SYSTEM = "You are an analyst who writes concise, factual reports about groups of related entities. Reply with JSON only."

REPORT_PROMPT = """Below are entities and relationships that form one community in a knowledge graph.
Write a report about this community using ONLY the information given.

Return JSON: {{"title": "short descriptive title (max 8 words)",
               "summary": "2-4 sentence overview of who/what is in this community and how they relate",
               "findings": ["3-5 key insights, each one sentence"]}}

Entities:
{entities}

Relationships:
{relationships}
"""


def detect_communities(kg: KnowledgeGraph, seed: int = 42) -> list[list[str]]:
    und = nx.Graph()
    und.add_nodes_from(kg.g.nodes)
    for s, t, data in kg.g.edges(data=True):
        w = und[s][t]["weight"] + data["weight"] if und.has_edge(s, t) else data["weight"]
        und.add_edge(s, t, weight=w)
    if und.number_of_edges() == 0:
        return []
    comms = nx.community.louvain_communities(und, weight="weight", seed=seed)
    return sorted((sorted(c) for c in comms), key=len, reverse=True)


def _community_context(kg: KnowledgeGraph, members: list[str], max_entities=30, max_rels=40) -> tuple[str, str]:
    ranked = sorted(members, key=lambda k: -kg.g.degree(k))[:max_entities]
    ents = "\n".join(
        f"- {kg.g.nodes[k]['name']} ({kg.g.nodes[k]['type']}): {kg.description(kg.g.nodes[k], 300)}" for k in ranked
    )
    member_set = set(members)
    rels = [
        kg.edge_summary(s, t, r)
        for s, t, r in kg.g.edges(keys=True)
        if s in member_set and t in member_set
    ]
    rels.sort(key=lambda e: -e["weight"])
    rel_text = "\n".join(
        f"- {e['source_name']} -[{e['relation']}]-> {e['target_name']}: {e['description'][:250]}" for e in rels[:max_rels]
    )
    return ents, rel_text or "(none)"


def build_reports(
    kg: KnowledgeGraph, llm: LLMClient, min_size: int = 3, max_communities: int = 40, workers: int = 4
) -> list[dict]:
    """Detect communities, write one LLM report per community, then store the assignment on the graph.

    If most reports fail (provider down, out of credits) this raises *before* touching anything,
    so the previous communities stay usable instead of being replaced by an empty set."""
    communities = detect_communities(kg)
    targets = [(cid, m) for cid, m in enumerate(communities) if len(m) >= min_size][:max_communities]
    errors: list[str] = []

    def report(item):
        cid, members = item
        ents, rels = _community_context(kg, members)
        try:
            data = parse_json(llm.complete(REPORT_SYSTEM, REPORT_PROMPT.format(entities=ents, relationships=rels),
                                           json_mode=True, max_tokens=1500))
        except Exception as exc:  # noqa: BLE001 - one failed report shouldn't kill the rest
            log.warning("Community %s report failed: %s", cid, exc)
            errors.append(str(exc))
            return None
        top = sorted(members, key=lambda k: -kg.g.degree(k))
        return {
            "id": cid,
            "title": str(data.get("title", f"Community {cid}")),
            "summary": str(data.get("summary", "")),
            "findings": [str(f) for f in data.get("findings", [])][:6],
            "size": len(members),
            "members": members,
            "top_entities": [kg.g.nodes[k]["name"] for k in top[:8]],
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        reports = [r for r in pool.map(report, targets) if r]
    if targets and len(errors) * 2 >= len(targets):
        raise RuntimeError(
            f"{len(errors)} of {len(targets)} community summaries failed, so the previous communities "
            f"were kept. Last error: {errors[-1]}"
        )

    with kg.lock:
        for key in kg.g.nodes:
            kg.g.nodes[key]["community"] = None
        for cid, members in enumerate(communities):
            for key in members:
                if key in kg.g:
                    kg.g.nodes[key]["community"] = cid
        kg.save()
    return reports


def report_text(r: dict) -> str:
    findings = "\n".join(f"  - {f}" for f in r["findings"])
    return f"{r['title']}\n{r['summary']}\nKey findings:\n{findings}"
