"""
Knowledge Graph endpoints — the Universal Document Ingestion & Knowledge
Graph Agent.

POST /api/knowledge-graph/build        — extract entities/relationships from
                                          every ingested chunk not yet
                                          processed, and upsert them into Neo4j
POST /api/knowledge-graph/search       — find entities by (partial) name,
                                          optional type filter
GET  /api/knowledge-graph/entity/{name} — full detail on one entity: its
                                          relationships and the source
                                          documents it was mentioned in
GET  /api/knowledge-graph/stats        — graph size summary

All routes are registered under the "/api/knowledge-graph" prefix from
app/main.py. Requires a running Neo4j instance (see docker-compose.yml at
the project root) and Ollama (the same local LLM used by the Copilot) for
entity extraction.
"""

from fastapi import APIRouter, Depends, HTTPException

from app.core.config import get_settings
from app.models.knowledge_graph_schemas import (
    BuildGraphResponse,
    EntityDetailResponse,
    GraphSearchRequest,
    GraphSearchResponse,
    GraphStatsResponse,
)
from app.services.entity_extraction_service import EntityExtractionService
from app.services.knowledge_graph_service import KnowledgeGraphService, get_knowledge_graph_service

router = APIRouter()


def _get_extraction_service() -> EntityExtractionService:
    settings = get_settings()
    return EntityExtractionService(ollama_base_url=settings.ollama_base_url, ollama_model=settings.ollama_model)


@router.post("/build", response_model=BuildGraphResponse, tags=["Knowledge Graph"])
def build_graph(
    service: KnowledgeGraphService = Depends(get_knowledge_graph_service),
    extraction_service: EntityExtractionService = Depends(_get_extraction_service),
) -> BuildGraphResponse:
    """
    Walk every ingested chunk file (data/processed/ingested_chunks/<doc_type>/*.json)
    not yet represented in the graph, extract entities/relationships from each
    via the local LLM, and upsert them into Neo4j. Safe to re-run — already
    processed chunks are skipped (see KnowledgeGraphService docstring).

    Run this after ingesting documents (see /api/ingestion) — independent of
    /api/embedding/build, since the graph and the vector store are separate
    representations of the same source chunks.
    """
    settings = get_settings()
    chunks_dir = settings.data_processed_dir / "ingested_chunks"
    try:
        return service.build_from_directory(chunks_dir, extraction_service)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"{exc} — run document ingestion first (see /api/ingestion).",
        ) from exc


@router.post("/search", response_model=GraphSearchResponse, tags=["Knowledge Graph"])
def search_graph(
    request: GraphSearchRequest, service: KnowledgeGraphService = Depends(get_knowledge_graph_service)
) -> GraphSearchResponse:
    """
    Search for entities by (partial, case-insensitive) name match, optionally
    filtered to one entity type (EQUIPMENT, PARAMETER, REGULATION, PERSON,
    DATE, LOCATION, ORGANIZATION). Results are ordered by how many document
    chunks mention the entity.
    """
    results = service.search_entities(query=request.query, entity_type=request.entity_type, limit=request.limit)
    return GraphSearchResponse(query=request.query, results=results)


@router.get("/entity/{name}", response_model=EntityDetailResponse, tags=["Knowledge Graph"])
def get_entity(
    name: str, service: KnowledgeGraphService = Depends(get_knowledge_graph_service)
) -> EntityDetailResponse:
    """
    Full detail on one entity: every relationship to other entities, and
    every source document/chunk it was mentioned in (for citation, mirroring
    the Copilot's source panel).
    """
    detail = service.get_entity_detail(name=name)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"Entity '{name}' not found in the knowledge graph.")
    return detail


@router.get("/stats", response_model=GraphStatsResponse, tags=["Knowledge Graph"])
def graph_stats(service: KnowledgeGraphService = Depends(get_knowledge_graph_service)) -> GraphStatsResponse:
    """Summary of graph size: entity/relationship/document/chunk counts, and
    a breakdown of entities by type."""
    return service.stats()