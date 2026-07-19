"""
Request/response schemas for the embedding + semantic search API.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class EmbedDirectoryResponseItem(BaseModel):
    file: str
    num_chunks: int


class EmbedDirectoryResponse(BaseModel):
    files_embedded: int
    total_chunks: int
    per_file: List[EmbedDirectoryResponseItem]


class SearchRequest(BaseModel):
    query: str = Field(description="Natural-language search query.")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of results to return.")
    doc_type: Optional[str] = Field(default=None, description="Optional filter, e.g. 'sop', 'safety_incident'.")


class SearchResultItem(BaseModel):
    chunk_id: str
    text: str
    doc_id: str
    doc_type: str
    source_file: str
    page_number: Optional[int] = None
    similarity: float = Field(description="Cosine similarity, higher is more relevant (roughly 0-1).")


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResultItem]


class VectorStoreStatsResponse(BaseModel):
    total_vectors: int