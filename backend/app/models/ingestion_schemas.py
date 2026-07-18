"""
Request/response schemas for the document ingestion API.

A "chunk" is the atomic unit produced by ingestion: a slice of text from one
source document, small enough to embed meaningfully (see app/services/
ingestion_service.py for the chunking logic), tagged with enough metadata to
trace it back to its source and to filter/display it later in the Copilot's
"Sources Found" panel.
"""

from typing import List, Optional

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """One chunk of extracted text plus its provenance metadata."""

    chunk_id: str = Field(description="Unique ID: <doc_id>_p<page>_c<chunk_index> for PDFs, <doc_id>_c<chunk_index> for CSV rows.")
    doc_id: str = Field(description="Identifier for the source document (filename stem, or filename_row<n> for CSV rows).")
    doc_type: str = Field(description="Caller-supplied category, e.g. 'sop', 'maintenance_log', 'safety_incident'.")
    source_file: str = Field(description="Original filename this chunk was extracted from.")
    page_number: Optional[int] = Field(default=None, description="1-indexed PDF page number. None for non-paginated sources like CSV rows.")
    chunk_index: int = Field(description="0-indexed position of this chunk within its source document/row.")
    text: str
    char_count: int


class IngestFileResponse(BaseModel):
    """Response after ingesting a single uploaded file."""

    source_file: str
    doc_type: str
    num_chunks: int
    output_path: str = Field(description="Where the chunk JSON was saved on disk.")
    preview: List[DocumentChunk] = Field(description="First few chunks, for a quick sanity check without fetching the full file.")


class IngestDirectoryRequest(BaseModel):
    """Batch-ingest every matching file in a server-side directory."""

    directory: str = Field(description="Path relative to data/raw/, e.g. 'osha_severe_injury'.")
    doc_type: str
    file_extension: Optional[str] = Field(default=None, description="Filter to only this extension, e.g. '.pdf' or '.csv'. If omitted, processes both.")
    text_columns: Optional[List[str]] = Field(default=None, description="For CSV files: which columns to concatenate into chunk text. If omitted, auto-detects free-text columns.")
    id_column: Optional[str] = Field(default=None, description="For CSV files: column to use as the row identifier in doc_id. If omitted, uses row index.")
    max_rows_per_file: Optional[int] = Field(default=None, description="For CSV files: cap rows processed per file, useful for a quick test run on a large dataset.")


class FileIngestSummary(BaseModel):
    source_file: str
    num_chunks: int


class IngestDirectoryResponse(BaseModel):
    files_processed: int
    total_chunks: int
    output_dir: str
    per_file: List[FileIngestSummary]


class IngestionStatusResponse(BaseModel):
    processed_doc_types: List[str]
    total_documents: int
    total_chunks: int