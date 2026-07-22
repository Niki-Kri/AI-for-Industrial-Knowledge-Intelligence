"""
Maintenance Intelligence & RCA Agent endpoint.

POST /api/rca/analyze — given an asset and an observed symptom, returns
grounded root-cause hypotheses + recommended actions, backed by real
embedded incident/maintenance-log documents and real knowledge graph
relationships (see app/services/rca_service.py for scope and grounding
strategy). Registered under the "/api/rca" prefix from app/main.py.
"""

from fastapi import APIRouter, Depends, HTTPException

from app.core.config import get_settings
from app.models.rca_schemas import RCAAnalyzeRequest, RCAAnalyzeResponse
from app.services.embedding_service import EmbeddingService, get_embedding_service
from app.services.knowledge_graph_service import KnowledgeGraphService, get_knowledge_graph_service
from app.services.rca_service import RCAConnectionError, RCAService

router = APIRouter()


def _get_rca_service(
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    graph_service: KnowledgeGraphService = Depends(get_knowledge_graph_service),
) -> RCAService:
    settings = get_settings()
    return RCAService(
        embedding_service=embedding_service,
        graph_service=graph_service,
        ollama_base_url=settings.ollama_base_url,
        ollama_model=settings.ollama_model,
    )


@router.post("/analyze", response_model=RCAAnalyzeResponse, tags=["RCA"])
def analyze_rca(
    request: RCAAnalyzeRequest, service: RCAService = Depends(_get_rca_service)
) -> RCAAnalyzeResponse:
    """
    Run root cause analysis for one asset/symptom pair. Returns
    grounded=False (no LLM call made) if nothing relevant is found in the
    embedded document corpus or the knowledge graph — see RCAService for
    the full grounding strategy.
    """
    try:
        result = service.analyze(
            asset_id=request.asset_id,
            symptom_description=request.symptom_description,
            predicted_rul=request.predicted_rul,
            sensor_snapshot=request.sensor_snapshot,
        )
    except RCAConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return RCAAnalyzeResponse(**result)