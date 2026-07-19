"""
Request/response schemas for the Expert Copilot RAG endpoint.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class CopilotAskRequest(BaseModel):
    query: str = Field(description="The operator's natural-language question.")
    top_k: int = Field(default=4, ge=1, le=10, description="How many source chunks to retrieve as context.")
    doc_type: Optional[str] = Field(default=None, description="Optional filter, e.g. restrict retrieval to 'sop' only.")


class CopilotSource(BaseModel):
    chunk_id: str
    doc_id: str
    doc_type: str
    source_file: str
    page_number: Optional[int] = None
    snippet: str = Field(description="The retrieved chunk text that grounded the answer.")
    similarity: float


class CopilotAskResponse(BaseModel):
    query: str
    answer: str
    sources: List[CopilotSource]
    model_used: str
    grounded: bool = Field(description="False if no relevant chunks were found and the model was not called.")