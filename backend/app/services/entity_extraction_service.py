"""
Entity extraction service — uses the local Ollama LLM (same model as the
Expert Copilot, see app/core/config.py) to pull structured entities and
relationships out of a chunk of plant-document text.

Kept separate from the graph-building service (app/services/knowledge_graph_service.py)
so extraction (LLM call, parsing, validation) can be tested independently of
Neo4j writes.

OUTPUT CONTRACT
---------------
The model is instructed to return ONLY a JSON object:
    {
      "entities": [{"name": ..., "type": ...}, ...],
      "relationships": [{"source": ..., "relation": ..., "target": ...}, ...]
    }
Entity types are constrained to a fixed vocabulary (see ENTITY_TYPES) so the
resulting graph doesn't fragment into hundreds of inconsistent ad-hoc labels.
Relationships are only kept if both endpoints appear in the entities list, so
the graph never contains a relationship dangling on an unrecognized entity.
"""

import json
import re
from typing import List

import requests

from app.models.knowledge_graph_schemas import EntityRef, ExtractedEntities, ExtractedRelationship

ENTITY_TYPES = [
    "EQUIPMENT",      # e.g. Valve 402, Pump P-7002, Compressor
    "PARAMETER",      # e.g. pressure limits, temperature thresholds, flow rates
    "REGULATION",     # e.g. standard/code/procedure references (SOP-7012-B, ISO-2858)
    "PERSON",         # named individuals (technicians, inspectors, engineers)
    "DATE",           # explicit dates or timeframes mentioned
    "LOCATION",       # units, sections, facilities
    "ORGANIZATION",   # vendors, manufacturers, regulatory bodies
]

_SYSTEM_PROMPT = f"""You are an information extraction engine for industrial plant documents.
Extract entities and relationships from the text below.

Entity types you may use (use EXACTLY these labels, nothing else): {", ".join(ENTITY_TYPES)}

Rules:
- Only extract entities that are explicitly named in the text (equipment tags, parameter names, standards/procedures, people, dates, locations, organizations).
- Do not invent entities that aren't in the text.
- Keep entity names short and canonical (e.g. "Valve 402" not "the valve labeled 402 mentioned earlier").
- Relationships must only reference entities you extracted.
- Return ONLY valid JSON, no markdown fences, no commentary, in exactly this shape:
{{"entities": [{{"name": "...", "type": "..."}}], "relationships": [{{"source": "...", "relation": "...", "target": "..."}}]}}
- If nothing is extractable, return {{"entities": [], "relationships": []}}
"""


class EntityExtractionError(RuntimeError):
    """Raised when the LLM output can't be parsed into valid structured
    entities after retrying once, or when Ollama can't be reached."""


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    return text


def _parse_response(raw: str) -> ExtractedEntities:
    cleaned = _strip_code_fences(raw)
    # The model occasionally wraps the JSON with a leading/trailing sentence
    # despite instructions — pull out the first {...} block defensively.
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise EntityExtractionError(f"No JSON object found in model output: {raw[:200]!r}")
    data = json.loads(match.group(0))

    raw_entities = data.get("entities", [])
    valid_names = set()
    entities: List[EntityRef] = []
    for e in raw_entities:
        name = str(e.get("name", "")).strip()
        etype = str(e.get("type", "")).strip().upper()
        if not name or etype not in ENTITY_TYPES:
            continue
        entities.append(EntityRef(name=name, type=etype))
        valid_names.add(name.lower())

    relationships: List[ExtractedRelationship] = []
    for r in data.get("relationships", []):
        source = str(r.get("source", "")).strip()
        target = str(r.get("target", "")).strip()
        relation = str(r.get("relation", "")).strip()
        if not source or not target or not relation:
            continue
        if source.lower() not in valid_names or target.lower() not in valid_names:
            continue  # drop relationships dangling on an unrecognized entity
        relationships.append(ExtractedRelationship(source=source, relation=relation, target=target))

    return ExtractedEntities(entities=entities, relationships=relationships)


class EntityExtractionService:
    def __init__(self, ollama_base_url: str, ollama_model: str):
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.ollama_model = ollama_model

    def _call_ollama(self, prompt: str) -> str:
        try:
            response = requests.post(
                f"{self.ollama_base_url}/api/generate",
                json={"model": self.ollama_model, "prompt": prompt, "stream": False, "format": "json"},
                timeout=120,
                # See copilot_service.py — bypasses proxy env vars that can
                # otherwise break local Ollama calls on some Windows setups.
                proxies={"http": "", "https": ""},
            )
            response.raise_for_status()
        except requests.exceptions.RequestException as exc:
            raise EntityExtractionError(
                f"Could not reach Ollama at {self.ollama_base_url} — is `ollama serve` running? "
                f"Underlying error: {type(exc).__name__}: {exc}"
            ) from exc
        return response.json().get("response", "").strip()

    def extract(self, text: str) -> ExtractedEntities:
        """Extract entities/relationships from one chunk of text. Retries
        once on a parse failure before giving up, since LLM JSON output is
        occasionally malformed on the first attempt."""
        prompt = f"{_SYSTEM_PROMPT}\n\nText:\n{text}\n\nJSON:"
        raw = self._call_ollama(prompt)
        try:
            return _parse_response(raw)
        except (json.JSONDecodeError, EntityExtractionError):
            raw_retry = self._call_ollama(prompt)
            return _parse_response(raw_retry)