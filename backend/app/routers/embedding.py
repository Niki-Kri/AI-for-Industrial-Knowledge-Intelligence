"""
Embedding + semantic search endpoints.

POST /api/embedding/build   — embed every chunk file under data/processed/ingested_chunks/ into ChromaDB
POST /api/embedding/search  — semantic search over everything embedded so far
GET  /api/embedding/stats   — how many vectors are currently stored

All routes are registered under the "/api/embedding" prefix from app/main.py.
This is the layer the Copilot's RAG endpoint (built next) calls into to
retrieve relevant chunks before asking the LLM to answer.
"""

from fastapi import APIRouter, Depends, HTTPException

from app.core.config import get_settings
from app.models.embedding_schemas import (
    EmbedDirectoryResponse,
    SearchRequest,
    SearchResponse,
    VectorStoreStatsResponse,
)
from app.services.embedding_service import EmbeddingService, get_embedding_service

router = APIRouter()


@router.post("/build", response_model=EmbedDirectoryResponse, tags=["Embedding"])
def build_index(service: EmbeddingService = Depends(get_embedding_service)) -> EmbedDirectoryResponse:
    """
    Embed every chunk file produced so far by the ingestion pipeline
    (data/processed/ingested_chunks/<doc_type>/*.json) into the ChromaDB
    vector store. Safe to re-run — embedding is upserted by chunk_id, so
    re-ingesting the same document won't create duplicates.

    Run this after ingesting new documents (see /api/ingestion) and before
    querying /api/embedding/search or the Copilot RAG endpoint.
    """
    settings = get_settings()
    chunks_dir = settings.data_processed_dir / "ingested_chunks"
    try:
        result = service.embed_directory(chunks_dir)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"{exc} — run document ingestion first (see /api/ingestion).",
        ) from exc
    return EmbedDirectoryResponse(**result)


@router.post("/search", response_model=SearchResponse, tags=["Embedding"])
def search(request: SearchRequest, service: EmbeddingService = Depends(get_embedding_service)) -> SearchResponse:
    """
    Semantic search over everything embedded so far. Returns the most
    relevant chunks for the query, optionally filtered to one doc_type.
    """
    results = service.search(query=request.query, top_k=request.top_k, doc_type=request.doc_type)
    return SearchResponse(query=request.query, results=results)


@router.get("/stats", response_model=VectorStoreStatsResponse, tags=["Embedding"])
def stats(service: EmbeddingService = Depends(get_embedding_service)) -> VectorStoreStatsResponse:
    """How many vectors are currently stored in the vector store."""
    return VectorStoreStatsResponse(**service.collection_stats())