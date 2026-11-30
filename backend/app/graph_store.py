"""The knowledge graph: entities are nodes, relationships are edges.

Persisted in PostgreSQL (`entities` / `relationships` tables), traversed with NetworkX in memory. A MultiDiGraph is used so
the same pair of entities can have several different relationships, e.g.
(Satya Nadella) -CEO_OF-> (Microsoft) and (Satya Nadella) -WORKS_FOR-> (Microsoft).

Entity resolution (deciding that two mentions are the same entity) happens in
`entity_key` (name normalisation, incl. titles like "Dr."), `_resolve_short_names`
(e.g. "Nadella" -> "Satya Nadella" when unambiguous inside one document) and
`_resolve_acronyms` / `_merge_nodes` ("MIT" -> "Massachusetts Institute of Technology").
"""

from __future__ import annotations

import re
import threading
from collections import Counter

import networkx as nx
from psycopg.types.json import Jsonb

from .db import Database

_CORP_SUFFIXES = r"(,?\s+(inc|corp|corporation|ltd|llc|plc|co|company|limited|gmbh)\.?)+$"
_HONORIFICS = r"^(dr|mr|mrs|ms|miss|prof|professor|sir|dame|rev)\.?\s+"
_ACRONYM_STOPWORDS = {"of", "the", "and", "for", "&", "de", "in", "on", "at"}
MAX_DESCRIPTIONS = 12


def strip_honorific(name: str) -> str:
    """'Dr. Amara Okafor' -> 'Amara Okafor' (only when a name remains after the title)."""
    stripped = re.sub(_HONORIFICS, "", name.strip(), flags=re.IGNORECASE)
    return stripped if stripped else name.strip()


def initials(name: str) -> str:
    """'Massachusetts Institute of Technology' -> 'MIT'."""
    words = [w for w in re.split(r"[\s-]+", name) if w and w.lower() not in _ACRONYM_STOPWORDS]
    return "".join(w[0] for w in words if w[0].isalpha()).upper()


def is_acronym(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Z]{2,6}", name.strip()))


def entity_key(name: str) -> str:
    """Normalise a name into a stable node id: 'The OpenAI, Inc.' -> 'openai', 'Dr. Jane Doe' -> 'jane doe'."""
    key = strip_honorific(name).lower()
    key = re.sub(r"^the\s+", "", key)
    key = re.sub(_CORP_SUFFIXES, "", key)
    key = key.replace("&", " and ")
    key = re.sub(r"[^\w\s-]", "", key)
    key = re.sub(r"[\s_-]+", " ", key).strip()
    return key


def _resolve_short_names(entities: list[dict]) -> dict[str, str]:
    """Map single-word PERSON names to the full name of the only matching person in the doc."""
    full_people = [e["name"] for e in entities if e["type"] == "PERSON" and len(e["name"].split()) > 1]
    mapping: dict[str, str] = {}
    for e in entities:
        if e["type"] != "PERSON" or len(e["name"].split()) != 1:
            continue
        short = e["name"].lower()
        matches = {
            p for p in full_people
            if short in (p.split()[0].lower(), p.split()[-1].lower())
        }
        if len(matches) == 1:
            mapping[e["name"]] = matches.pop()
    return mapping


def _resolve_acronyms(names: list[str], candidates: list[str]) -> dict[str, str]:
    """Map 'MIT' -> 'Massachusetts Institute of Technology' when exactly one candidate has those initials."""
    mapping: dict[str, str] = {}
    multiword = {entity_key(c): c for c in candidates if len(c.split()) > 1}
    for n in names:
        if not is_acronym(n):
            continue
        matches = {k for k, full in multiword.items() if initials(full) == n.strip()}
        if len(matches) == 1:
            mapping[n] = multiword[matches.pop()]
    return mapping


class KnowledgeGraph:
    """Stored in the `entities` / `relationships` tables; traversed in memory with NetworkX.

    Postgres is the source of truth. NetworkX gives us fast graph algorithms
    (shortest paths, neighbourhoods, Louvain communities) without writing recursive SQL.
    Pass db=None for a purely in-memory graph (used by unit tests).
    """

    def __init__(self, db: Database | None = None):
        self.db = db
        self.lock = threading.RLock()
        self.g = nx.MultiDiGraph()
        self.load()

    # ------------------------------------------------------------------ persistence
    def load(self):
        if self.db is None:
            return
        g = nx.MultiDiGraph()
        with self.db.connection() as conn:
            for r in conn.execute("SELECT * FROM entities"):
                g.add_node(r["id"], name=r["name"], type=r["type"], type_counts=r["type_counts"],
                           descriptions=r["descriptions"], chunk_ids=r["chunk_ids"], doc_ids=r["doc_ids"],
                           aliases=r["aliases"], community=r["community"])
            for r in conn.execute("SELECT * FROM relationships"):
                g.add_edge(r["source"], r["target"], key=r["relation"], relation=r["relation"],
                           weight=r["weight"], descriptions=r["descriptions"],
                           chunk_ids=r["chunk_ids"], doc_ids=r["doc_ids"])
        with self.lock:
            self.g = g

    def save(self):
        """Write the whole graph in one transaction (entity embeddings are kept)."""
        if self.db is None:
            return
        with self.lock:
            nodes = [
                (k, n["name"], n["type"], self.description(n), Jsonb(n.get("aliases", [])),
                 Jsonb(n["descriptions"]), Jsonb(n["type_counts"]), Jsonb(n["chunk_ids"]),
                 Jsonb(n["doc_ids"]), n.get("community"))
                for k, n in self.g.nodes(data=True)
            ]
            edges = [
                (s, t, r, d["weight"], Jsonb(d["descriptions"]), Jsonb(d["chunk_ids"]), Jsonb(d["doc_ids"]))
                for s, t, r, d in self.g.edges(keys=True, data=True)
            ]
            ids = [n[0] for n in nodes]
        with self.db.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO entities (id, name, type, description, aliases, descriptions, type_counts,
                                         chunk_ids, doc_ids, community)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (id) DO UPDATE SET
                     name = EXCLUDED.name, type = EXCLUDED.type, description = EXCLUDED.description,
                     aliases = EXCLUDED.aliases, descriptions = EXCLUDED.descriptions,
                     type_counts = EXCLUDED.type_counts, chunk_ids = EXCLUDED.chunk_ids,
                     doc_ids = EXCLUDED.doc_ids, community = EXCLUDED.community""",
                nodes,
            )
            cur.execute("DELETE FROM entities WHERE NOT (id = ANY(%s))", (ids,))
            cur.execute("DELETE FROM relationships")
            cur.executemany(
                """INSERT INTO relationships (source, target, relation, weight, descriptions, chunk_ids, doc_ids)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                edges,
            )

    # ------------------------------------------------------------------ building
    def add_document(self, doc_id: str, chunk_extractions: list[tuple[str, dict]]) -> set[str]:
        """Merge one document's extractions into the graph. Returns the touched node keys."""
        all_entities = [e for _, ex in chunk_extractions for e in ex["entities"]]
        touched: set[str] = set()

        with self.lock:
            alias = _resolve_short_names(all_entities)
            doc_names = [e["name"] for e in all_entities]
            graph_names = [n["name"] for _, n in self.g.nodes(data=True)]
            alias.update(_resolve_acronyms(doc_names, doc_names + graph_names))
            for chunk_id, ex in chunk_extractions:
                for e in ex["entities"]:
                    name = alias.get(e["name"], e["name"])
                    key = entity_key(name)
                    if not key:
                        continue
                    self._add_entity(key, name, e["type"], e["description"], chunk_id, doc_id,
                                     alias_of=e["name"] if name != e["name"] else None)
                    touched.add(key)
                for r in ex["relationships"]:
                    src = entity_key(alias.get(r["source"], r["source"]))
                    tgt = entity_key(alias.get(r["target"], r["target"]))
                    if not src or not tgt or src == tgt:
                        continue
                    for k, n in ((src, r["source"]), (tgt, r["target"])):
                        if k not in self.g:
                            self._add_entity(k, alias.get(n, n), "CONCEPT", "", chunk_id, doc_id)
                    self._add_relationship(src, tgt, r, chunk_id, doc_id)
                    touched.update((src, tgt))

            # The reverse case: an acronym node ("MIT") that already exists from an earlier
            # document, and this document introduced the full name -> merge it in.
            for key in list(touched):
                if key not in self.g:
                    continue
                full = self.g.nodes[key]["name"]
                if len(full.split()) < 2:
                    continue
                acronym_key = initials(full).lower()
                if acronym_key != key and acronym_key in self.g and is_acronym(self.g.nodes[acronym_key]["name"]):
                    others = [n for _, n in self.g.nodes(data=True)
                              if len(n["name"].split()) > 1 and initials(n["name"]).lower() == acronym_key]
                    if len(others) == 1:
                        self._merge_nodes(keep=key, drop=acronym_key)
                        touched.discard(acronym_key)
        return touched

    def _merge_nodes(self, keep: str, drop: str):
        """Fold node `drop` into node `keep` (edges, descriptions, sources, aliases)."""
        k, d = self.g.nodes[keep], self.g.nodes[drop]
        for etype, c in d["type_counts"].items():
            k["type_counts"][etype] = k["type_counts"].get(etype, 0) + c
        for field in ("descriptions", "chunk_ids", "doc_ids", "aliases"):
            for v in d.get(field, []):
                if v not in k[field]:
                    k[field].append(v)
        if d["name"] not in k["aliases"]:
            k["aliases"].append(d["name"])
        for s, t, rel, data in list(self.g.in_edges(drop, keys=True, data=True)) + list(
            self.g.out_edges(drop, keys=True, data=True)
        ):
            s2, t2 = (keep if s == drop else s), (keep if t == drop else t)
            if s2 == t2:
                continue
            if self.g.has_edge(s2, t2, key=rel):
                e = self.g.edges[s2, t2, rel]
                e["weight"] += data["weight"]
                for field in ("descriptions", "chunk_ids", "doc_ids"):
                    e[field] += [v for v in data[field] if v not in e[field]]
            else:
                self.g.add_edge(s2, t2, key=rel, **data)
        self.g.remove_node(drop)

    def _add_entity(self, key, name, etype, description, chunk_id, doc_id, alias_of=None):
        name = strip_honorific(name)
        if key not in self.g:
            self.g.add_node(key, name=name, type=etype, type_counts={}, descriptions=[],
                            chunk_ids=[], doc_ids=[], aliases=[], community=None)
        node = self.g.nodes[key]
        node["type_counts"][etype] = node["type_counts"].get(etype, 0) + 1
        # majority vote, but a specific type beats the CONCEPT fallback
        counts = Counter(node["type_counts"])
        specific = {t: c for t, c in counts.items() if t != "CONCEPT"}
        node["type"] = max(specific or counts, key=(specific or counts).get)
        # prefer the longest observed spelling as the display name ("Microsoft Corporation" > "Microsoft")
        if len(name) > len(node["name"]) and entity_key(name) == key:
            node["name"] = name
        if alias_of and alias_of not in node["aliases"]:
            node["aliases"].append(alias_of)
        if description and len(node["descriptions"]) < MAX_DESCRIPTIONS and description not in node["descriptions"]:
            node["descriptions"].append(description)
        if chunk_id not in node["chunk_ids"]:
            node["chunk_ids"].append(chunk_id)
        if doc_id not in node["doc_ids"]:
            node["doc_ids"].append(doc_id)

    def _add_relationship(self, src, tgt, r, chunk_id, doc_id):
        rel = r["relation"]
        if self.g.has_edge(src, tgt, key=rel):
            edge = self.g.edges[src, tgt, rel]
            edge["weight"] += r["strength"]
            if r["description"] and r["description"] not in edge["descriptions"] and len(edge["descriptions"]) < MAX_DESCRIPTIONS:
                edge["descriptions"].append(r["description"])
            if chunk_id not in edge["chunk_ids"]:
                edge["chunk_ids"].append(chunk_id)
            if doc_id not in edge["doc_ids"]:
                edge["doc_ids"].append(doc_id)
        else:
            self.g.add_edge(src, tgt, key=rel, relation=rel, weight=r["strength"],
                            descriptions=[r["description"]] if r["description"] else [],
                            chunk_ids=[chunk_id], doc_ids=[doc_id])

    def rebuild(self, extractions_by_doc: dict[str, list[tuple[str, dict]]]):
        with self.lock:
            # keep community assignments for entities that survive the rebuild, so colours,
            # community filters and community reports in answers keep working
            communities = {k: n.get("community") for k, n in self.g.nodes(data=True)}
            self.g = nx.MultiDiGraph()
            for doc_id, chunk_extractions in extractions_by_doc.items():
                self.add_document(doc_id, chunk_extractions)
            for k, n in self.g.nodes(data=True):
                n["community"] = communities.get(k)

    # ------------------------------------------------------------------ helpers / views
    @staticmethod
    def description(node: dict, max_chars: int = 700) -> str:
        text = " ".join(node.get("descriptions", []))
        return text if len(text) <= max_chars else text[: max_chars - 1] + "…"

    def entity_text(self, key: str) -> str:
        """The text we embed for an entity (used to find graph entry points by meaning)."""
        n = self.g.nodes[key]
        aliases = f" Also known as: {', '.join(n['aliases'])}." if n.get("aliases") else ""
        return f"{n['name']} ({n['type']}): {self.description(n)}{aliases}"

    def node_summary(self, key: str) -> dict:
        n = self.g.nodes[key]
        return {
            "id": key,
            "name": n["name"],
            "type": n["type"],
            "description": self.description(n),
            "degree": self.g.degree(key),
            "community": n.get("community"),
            "doc_ids": n["doc_ids"],
            "aliases": n.get("aliases", []),
        }

    def edge_summary(self, src: str, tgt: str, rel: str) -> dict:
        e = self.g.edges[src, tgt, rel]
        return {
            "source": src,
            "target": tgt,
            "source_name": self.g.nodes[src]["name"],
            "target_name": self.g.nodes[tgt]["name"],
            "relation": rel,
            "description": " ".join(e["descriptions"]),
            "weight": e["weight"],
            "doc_ids": e["doc_ids"],
            "chunk_ids": e["chunk_ids"],
        }

    def edges_of(self, key: str) -> list[dict]:
        out = [self.edge_summary(s, t, k) for s, t, k in self.g.out_edges(key, keys=True)]
        out += [self.edge_summary(s, t, k) for s, t, k in self.g.in_edges(key, keys=True)]
        return sorted(out, key=lambda e: -e["weight"])

    def edges_between(self, a: str, b: str) -> list[dict]:
        out = []
        for s, t in ((a, b), (b, a)):
            if self.g.has_edge(s, t):
                out += [self.edge_summary(s, t, k) for k in self.g[s][t]]
        return out

    def shortest_paths(self, a: str, b: str, max_paths: int = 3, cutoff: int = 5) -> list[list[str]]:
        """Paths ignoring edge direction - 'how is A connected to B?'."""
        if a not in self.g or b not in self.g:
            return []
        und = nx.Graph(self.g.to_undirected(as_view=True))
        try:
            paths = []
            for p in nx.shortest_simple_paths(und, a, b):
                if len(p) - 1 > cutoff or len(paths) >= max_paths:
                    break
                paths.append(p)
            return paths
        except nx.NetworkXNoPath:
            return []

    def find_by_name(self, text: str) -> list[str]:
        """Entities whose name/alias literally appears in `text` (word-boundary match)."""
        lowered = f" {re.sub(r'[^\w\s]', ' ', text.lower())} "
        lowered = re.sub(r"\s+", " ", lowered)
        hits = []
        for key, n in self.g.nodes(data=True):
            for candidate in [key, entity_key(n["name"]), *[entity_key(a) for a in n.get("aliases", [])]]:
                if len(candidate) >= 3 and f" {candidate} " in lowered:
                    hits.append(key)
                    break
        # longer names first ("new york times" before "new york")
        return sorted(hits, key=len, reverse=True)

    def stats(self) -> dict:
        types = Counter(n["type"] for _, n in self.g.nodes(data=True))
        relations = Counter(k for _, _, k in self.g.edges(keys=True))
        return {
            "entities": self.g.number_of_nodes(),
            "relationships": self.g.number_of_edges(),
            "entity_types": dict(types.most_common()),
            "top_relations": dict(relations.most_common(10)),
        }
