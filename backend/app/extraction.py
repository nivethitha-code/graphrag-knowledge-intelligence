"""LLM-based entity & relationship extraction (the "Graph" in GraphRAG).

For every chunk we ask the LLM for a JSON object:

    {"entities": [{"name", "type", "description"}],
     "relationships": [{"source", "target", "relation", "description", "strength"}]}

The results are cleaned up here and later merged into the knowledge graph.
"""

from __future__ import annotations

import logging
import re

from .llm import LLMClient, parse_json

log = logging.getLogger(__name__)

EXTRACTION_SYSTEM = """You are an expert information-extraction system that builds knowledge graphs.
You read a passage of text and return ONLY a JSON object, with no commentary."""

EXTRACTION_PROMPT = """Extract the important entities and the relationships between them from the text below.

Entity types (use exactly one of these): {entity_types}

Rules:
1. Entities
   - "name": the full canonical name, Title Case for proper nouns (e.g. "Satya Nadella", not "Nadella" or "he";
     "Microsoft", not "the company"). Resolve pronouns and short forms to the full name when the text makes it clear.
   - "type": one of the entity types above.
   - "description": one or two sentences describing the entity using ONLY facts stated in the text.
   - Skip generic words (e.g. "people", "the report") and plain dates/numbers.
2. Relationships
   - "source" and "target" must be names of entities you listed.
   - "relation": a short UPPER_SNAKE_CASE verb phrase, e.g. FOUNDED, CEO_OF, WORKS_FOR, ACQUIRED, INVESTED_IN,
     PARTNERED_WITH, LOCATED_IN, PARTICIPATED_IN, AUTHORED, COMPETES_WITH, PART_OF, RELATED_TO.
   - "description": one sentence explaining the relationship, with any dates or amounts mentioned.
   - "strength": integer 1-10, how strong/explicit the relationship is in the text.
3. Only extract what the text supports. Do not invent facts.

Return JSON in exactly this shape:
{{"entities": [{{"name": "...", "type": "...", "description": "..."}}],
  "relationships": [{{"source": "...", "target": "...", "relation": "...", "description": "...", "strength": 7}}]}}

Text:
\"\"\"
{text}
\"\"\"
"""


def _clean_name(name: str) -> str:
    name = re.sub(r"\s+", " ", str(name)).strip().strip("\"'`.,;:")
    return name


def _clean_relation(rel: str) -> str:
    rel = re.sub(r"[^A-Za-z0-9]+", "_", str(rel)).strip("_").upper()
    return rel or "RELATED_TO"


def normalize_extraction(raw: dict, entity_types: list[str]) -> dict:
    """Validate and tidy the LLM output so the graph only receives clean data."""
    allowed = {t.upper() for t in entity_types}
    entities: dict[str, dict] = {}
    for e in raw.get("entities") or []:
        if not isinstance(e, dict):
            continue
        name = _clean_name(e.get("name", ""))
        if len(name) < 2:
            continue
        etype = str(e.get("type", "")).strip().upper().replace(" ", "_")
        if etype not in allowed:
            etype = "CONCEPT"
        key = name.lower()
        if key in entities:  # same entity listed twice in one chunk
            if e.get("description"):
                entities[key]["description"] += " " + str(e["description"]).strip()
            continue
        entities[key] = {"name": name, "type": etype, "description": str(e.get("description") or "").strip()}

    relationships = []
    for r in raw.get("relationships") or []:
        if not isinstance(r, dict):
            continue
        src, tgt = _clean_name(r.get("source", "")), _clean_name(r.get("target", ""))
        if len(src) < 2 or len(tgt) < 2 or src.lower() == tgt.lower():
            continue
        # LLMs sometimes reference an entity they forgot to list - keep it rather than lose the fact.
        for n in (src, tgt):
            entities.setdefault(n.lower(), {"name": n, "type": "CONCEPT", "description": ""})
        try:
            strength = int(float(r.get("strength", 5)))
        except (TypeError, ValueError):
            strength = 5
        relationships.append(
            {
                "source": src,
                "target": tgt,
                "relation": _clean_relation(r.get("relation", "RELATED_TO")),
                "description": str(r.get("description") or "").strip(),
                "strength": max(1, min(10, strength)),
            }
        )
    return {"entities": list(entities.values()), "relationships": relationships}


def extract_from_chunk(
    llm: LLMClient, text: str, entity_types: list[str], model: str | None = None
) -> dict:
    prompt = EXTRACTION_PROMPT.format(entity_types=", ".join(entity_types), text=text)
    last_error: Exception | None = None
    for _ in range(2):  # one retry if the model returns broken JSON
        reply = llm.complete(EXTRACTION_SYSTEM, prompt, json_mode=True, max_tokens=4096, model=model)
        try:
            return normalize_extraction(parse_json(reply), entity_types)
        except (ValueError, TypeError) as exc:
            last_error = exc
            log.warning("Could not parse extraction JSON, retrying: %s", exc)
    raise ValueError(f"LLM returned invalid JSON for extraction: {last_error}")
