"""
Maintenance Intelligence & RCA Agent — on-demand root cause analysis.

Fuses three things this project actually has data for (see project_memory.md
"Not yet built" / gap analysis — this agent deliberately does NOT reference
work orders or OEM manuals, since no such dataset exists here):

  1. RUL prediction context (optional, passed in by the caller — the
     frontend already calls /api/rul/predict for its dashboard, and can pass
     that result through here)
  2. Embedded incident / maintenance-log documents (via EmbeddingService —
     the same OSHA/maintenance corpus the Copilot searches)
  3. Knowledge graph relationships for the asset (via KnowledgeGraphService
     — equipment connections extracted by the Knowledge Graph Agent)

GROUNDING STRATEGY
-------------------
Mirrors CopilotService: if neither incident search nor the knowledge graph
returns anything relevant for the given asset, the LLM is not called and the
response says so plainly (grounded=False) rather than letting the model
invent a plausible-sounding but unfounded root cause — RCA output feeds
maintenance decisions, so a fabricated hypothesis is worse than no answer.
"""

import json
import re
from typing import Dict, List, Optional

import requests

from app.models.rca_schemas import (
    ContributingIncident,
    GraphRelationshipRef,
    RootCauseHypothesis,
)
from app.services.embedding_service import EmbeddingService
from app.services.knowledge_graph_service import KnowledgeGraphService

MIN_SIMILARITY_FOR_INCIDENT = 0.2
MAX_INCIDENTS = 5
MAX_GRAPH_RELATIONSHIPS = 8

_SYSTEM_PROMPT = """You are an industrial Root Cause Analysis (RCA) assistant.
You are given: an asset, a symptom description, optional RUL/sensor context,
retrieved incident/maintenance-log excerpts, and known equipment relationships
from a knowledge graph.

Using ONLY this evidence:
- Propose 1-3 plausible root cause hypotheses.
- For each, state the evidence_basis in plain language: which excerpt(s) or
  relationship(s) support it. Do not invent a numeric confidence percentage —
  describe evidence strength in words instead (e.g. "directly supported by a
  matching incident record" vs "weakly inferred from equipment type alone").
- Propose 1-4 concrete recommended actions a maintenance team could take next.
- Do not invent equipment, incidents, or facts not present in the evidence.
- If the evidence is thin, say so honestly in the summary rather than overstating confidence.

Return ONLY valid JSON, no markdown fences, no commentary, in exactly this shape:
{"summary": "...", "hypotheses": [{"hypothesis": "...", "evidence_basis": "..."}], "recommended_actions": ["...", "..."]}
"""


class RCAConnectionError(RuntimeError):
    """Raised when the Ollama server can't be reached, so the router can
    turn this into a clean HTTP 503 instead of an unhandled exception."""


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    return text


class RCAService:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        graph_service: KnowledgeGraphService,
        ollama_base_url: str,
        ollama_model: str,
    ):
        self.embedding_service = embedding_service
        self.graph_service = graph_service
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.ollama_model = ollama_model

    # -- Evidence gathering ------------------------------------------------
    def _gather_incidents(self, symptom_description: str) -> List[ContributingIncident]:
        matches = self.embedding_service.search(query=symptom_description, top_k=MAX_INCIDENTS)
        relevant = [m for m in matches if m["similarity"] >= MIN_SIMILARITY_FOR_INCIDENT]
        return [
            ContributingIncident(
                chunk_id=m["chunk_id"],
                source_file=m["source_file"],
                doc_type=m["doc_type"],
                snippet=m["text"],
                similarity=m["similarity"],
            )
            for m in relevant
        ]

    def _gather_graph_context(self, asset_id: str) -> List[GraphRelationshipRef]:
        search_results = self.graph_service.search_entities(query=asset_id, entity_type=None, limit=1)
        if not search_results:
            return []
        detail = self.graph_service.get_entity_detail(name=search_results[0].name)
        if not detail:
            return []
        return [
            GraphRelationshipRef(
                relation=r.relation,
                direction=r.direction,
                other_entity=r.other_entity,
                other_entity_type=r.other_entity_type,
            )
            for r in detail.relationships[:MAX_GRAPH_RELATIONSHIPS]
        ]

    # -- LLM synthesis ------------------------------------------------------
    def _build_prompt(
        self,
        asset_id: str,
        symptom_description: str,
        predicted_rul: Optional[float],
        sensor_snapshot: Optional[Dict[str, float]],
        incidents: List[ContributingIncident],
        graph_context: List[GraphRelationshipRef],
    ) -> str:
        context_blocks = [f"Asset: {asset_id}", f"Symptom reported: {symptom_description}"]

        if predicted_rul is not None:
            context_blocks.append(f"Model-predicted Remaining Useful Life: {predicted_rul} cycles")
        if sensor_snapshot:
            sensor_lines = ", ".join(f"{k}={v}" for k, v in sensor_snapshot.items())
            context_blocks.append(f"Sensor snapshot at time of observation: {sensor_lines}")

        if incidents:
            context_blocks.append("\n--- Retrieved incident/maintenance-log excerpts ---")
            for i, inc in enumerate(incidents, start=1):
                context_blocks.append(f"[{i}] ({inc.source_file}, {inc.doc_type}): {inc.snippet}")

        if graph_context:
            context_blocks.append("\n--- Known equipment relationships (knowledge graph) ---")
            for rel in graph_context:
                arrow = "->" if rel.direction == "outgoing" else "<-"
                context_blocks.append(f"{asset_id} {arrow} [{rel.relation}] {arrow} {rel.other_entity} ({rel.other_entity_type})")

        context = "\n".join(context_blocks)
        return f"{_SYSTEM_PROMPT}\n\n{context}\n\nJSON:"

    def _call_ollama(self, prompt: str) -> str:
        try:
            response = requests.post(
                f"{self.ollama_base_url}/api/generate",
                json={"model": self.ollama_model, "prompt": prompt, "stream": False, "format": "json"},
                timeout=120,
                proxies={"http": "", "https": ""},
            )
            response.raise_for_status()
        except requests.exceptions.RequestException as exc:
            raise RCAConnectionError(
                f"Could not reach Ollama at {self.ollama_base_url} — is `ollama serve` running? "
                f"Underlying error: {type(exc).__name__}: {exc}"
            ) from exc
        return response.json().get("response", "").strip()

    def _parse_llm_output(self, raw: str) -> dict:
        cleaned = _strip_code_fences(raw)
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            return {"summary": "The model's output could not be parsed.", "hypotheses": [], "recommended_actions": []}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {"summary": "The model's output could not be parsed.", "hypotheses": [], "recommended_actions": []}

    # -- Public entrypoint ------------------------------------------------
    def analyze(
        self,
        asset_id: str,
        symptom_description: str,
        predicted_rul: Optional[float] = None,
        sensor_snapshot: Optional[Dict[str, float]] = None,
    ) -> dict:
        incidents = self._gather_incidents(symptom_description)
        graph_context = self._gather_graph_context(asset_id)

        if not incidents and not graph_context:
            return {
                "asset_id": asset_id,
                "grounded": False,
                "summary": (
                    "No related incidents, maintenance logs, or knowledge graph relationships were found "
                    "for this asset/symptom combination. Confirm the relevant documents have been ingested "
                    "and embedded (see /api/ingestion and /api/embedding), and that the knowledge graph has "
                    "been built (see /api/knowledge-graph/build)."
                ),
                "root_cause_hypotheses": [],
                "contributing_incidents": [],
                "graph_relationships": [],
                "recommended_actions": [],
                "model_used": self.ollama_model,
            }

        prompt = self._build_prompt(asset_id, symptom_description, predicted_rul, sensor_snapshot, incidents, graph_context)
        raw = self._call_ollama(prompt)
        parsed = self._parse_llm_output(raw)

        hypotheses = [
            RootCauseHypothesis(hypothesis=h.get("hypothesis", ""), evidence_basis=h.get("evidence_basis", ""))
            for h in parsed.get("hypotheses", [])
            if h.get("hypothesis")
        ]

        return {
            "asset_id": asset_id,
            "grounded": True,
            "summary": parsed.get("summary", ""),
            "root_cause_hypotheses": hypotheses,
            "contributing_incidents": incidents,
            "graph_relationships": graph_context,
            "recommended_actions": parsed.get("recommended_actions", []),
            "model_used": self.ollama_model,
        }