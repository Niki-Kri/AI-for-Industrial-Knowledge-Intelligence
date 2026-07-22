"""
Request/response schemas for the Maintenance Intelligence & RCA Agent.

SCOPE (read before extending)
------------------------------
This agent performs ON-DEMAND root cause analysis for a given asset and
symptom description. It does NOT run continuous/real-time anomaly
detection — there is no live telemetry stream in this project, so the
"Active Alerts" list an operator picks from is still operator/dashboard
-driven, not machine-generated. What IS real: given an asset + a symptom,
this agent grounds its hypothesis generation in your actual RUL model
predictions, actual embedded incident/maintenance-log documents, and the
actual knowledge graph — via a local LLM constrained to that evidence.
"""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class RCAAnalyzeRequest(BaseModel):
    asset_id: str = Field(description="Equipment identifier or name, e.g. 'Pump P-7002'.")
    symptom_description: str = Field(description="What was observed, e.g. 'Vibration anomaly at 12kHz, peak 2.84 mm/s'.")
    predicted_rul: Optional[float] = Field(default=None, description="Optional RUL prediction (cycles) for this asset, if available.")
    sensor_snapshot: Optional[Dict[str, float]] = Field(default=None, description="Optional raw sensor readings at time of observation.")


class ContributingIncident(BaseModel):
    chunk_id: str
    source_file: str
    doc_type: str
    snippet: str
    similarity: float


class GraphRelationshipRef(BaseModel):
    relation: str
    direction: str
    other_entity: str
    other_entity_type: str


class RootCauseHypothesis(BaseModel):
    hypothesis: str
    evidence_basis: str = Field(description="Why the model proposed this, grounded in the retrieved evidence — not a fabricated confidence score.")


class RCAAnalyzeResponse(BaseModel):
    asset_id: str
    grounded: bool = Field(description="False if no relevant incidents/documents/graph context were found — hypotheses are omitted in that case.")
    summary: str
    root_cause_hypotheses: List[RootCauseHypothesis]
    contributing_incidents: List[ContributingIncident]
    graph_relationships: List[GraphRelationshipRef]
    recommended_actions: List[str]
    model_used: str