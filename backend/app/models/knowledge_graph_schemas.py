"""
Request/response schemas for the Knowledge Graph API.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class EntityRef(BaseModel):
    name: str
    type: str


class ExtractedRelationship(BaseModel):
    source: str
    relation: str
    target: str


class ExtractedEntities(BaseModel):
    """Raw structured output of one chunk's entity extraction pass."""

    entities: List[EntityRef]
    relationships: List[ExtractedRelationship]


class BuildGraphResponse(BaseModel):
    chunks_processed: int
    chunks_skipped: int
    entities_upserted: int
    relationships_upserted: int


class GraphSearchRequest(BaseModel):
    query: str = Field(description="Entity name or partial name to search for.")
    entity_type: Optional[str] = Field(default=None, description="Optional filter, e.g. 'EQUIPMENT'.")
    limit: int = Field(default=10, ge=1, le=50)


class GraphSearchResultItem(BaseModel):
    name: str
    type: str
    mention_count: int


class GraphSearchResponse(BaseModel):
    query: str
    results: List[GraphSearchResultItem]


class NeighborRelationship(BaseModel):
    relation: str
    direction: str = Field(description="'outgoing' or 'incoming', relative to the queried entity.")
    other_entity: str
    other_entity_type: str


class SourceDocumentRef(BaseModel):
    doc_id: str
    source_file: str
    doc_type: str
    chunk_id: str
    page_number: Optional[int] = None
    snippet: str


class EntityDetailResponse(BaseModel):
    name: str
    type: str
    relationships: List[NeighborRelationship]
    source_documents: List[SourceDocumentRef]


class GraphStatsResponse(BaseModel):
    total_entities: int
    total_relationships: int
    total_documents: int
    total_chunks: int
    entities_by_type: dict