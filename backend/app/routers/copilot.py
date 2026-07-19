"""
Expert Copilot endpoint — the real RAG backend for the frontend chat.

POST /api/copilot/ask — operator question in, grounded answer + cited
source chunks out. Registered under the "/api/copilot" prefix from
app/main.py. This replaces the frontend's mocked setTimeout/string-matching
copilot response (see submitCopilotQuery() in index.html).
"""

from fastapi import APIRouter, Depends, HTTPException

from app.core.config import get_settings
from app.models.copilot_schemas import CopilotAskRequest, CopilotAskResponse
from app.services.copilot_service import CopilotService, OllamaConnectionError
from app.services.embedding_service import EmbeddingService, get_embedding_service

router = APIRouter()


def _get_copilot_service(
    embedding_service: EmbeddingService = Depends(get_embedding_service),
) -> CopilotService:
    settings = get_settings()
    return CopilotService(
        embedding_service=embedding_service,
        ollama_base_url=settings.ollama_base_url,
        ollama_model=settings.ollama_model,
    )


@router.post("/ask", response_model=CopilotAskResponse, tags=["Copilot"])
def ask_copilot(
    request: CopilotAskRequest, service: CopilotService = Depends(_get_copilot_service)
) -> CopilotAskResponse:
    """
    Ask the Expert Copilot a question. Retrieves the most relevant indexed
    document chunks, then asks the local Ollama LLM to answer using only
    that context. Returns "I couldn't find anything relevant" (without
    calling the LLM) if nothing in the index is a good enough match —
    see MIN_SIMILARITY_TO_ANSWER in copilot_service.py.
    """
    try:
        result = service.ask(query=request.query, top_k=request.top_k, doc_type=request.doc_type)
    except OllamaConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return CopilotAskResponse(**result)