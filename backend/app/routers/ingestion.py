"""
Document ingestion endpoints.

POST /api/ingestion/upload            — upload one PDF or CSV, ingest it immediately
POST /api/ingestion/ingest-directory  — batch-ingest every matching file already sitting in data/raw/<directory>
GET  /api/ingestion/status            — summary of everything ingested so far

All routes are registered under the "/api/ingestion" prefix from app/main.py.
Output chunk JSON is written under data/processed/ingested_chunks/<doc_type>/,
which the embedding/vector-store service (built next) will read from.
"""

import shutil
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.core.config import get_settings
from app.models.ingestion_schemas import (
    IngestDirectoryRequest,
    IngestDirectoryResponse,
    IngestFileResponse,
    IngestionStatusResponse,
    FileIngestSummary,
)
from app.services.ingestion_service import IngestionService

router = APIRouter()


def _get_service() -> IngestionService:
    settings = get_settings()
    return IngestionService(settings.data_processed_dir / "ingested_chunks")


@router.post("/upload", response_model=IngestFileResponse, tags=["Ingestion"])
async def upload_document(
    file: UploadFile = File(...),
    doc_type: str = Form(..., description="e.g. 'sop', 'maintenance_log', 'safety_incident'"),
) -> IngestFileResponse:
    """
    Upload a single PDF or CSV, extract + chunk it, and save the chunks to
    disk. Mirrors the dashboard's "UPLOAD NEW" button.
    """
    settings = get_settings()
    service = _get_service()

    dest = settings.uploads_dir / file.filename
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    suffix = dest.suffix.lower()
    if suffix == ".pdf":
        chunks = service.ingest_pdf(dest, doc_type)
    elif suffix == ".csv":
        chunks = service.ingest_csv(dest, doc_type)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}. Only .pdf and .csv are supported.")

    if not chunks:
        raise HTTPException(status_code=422, detail="No extractable text found in the uploaded file.")

    out_path = service.save_chunks(chunks, doc_type, dest.stem)

    return IngestFileResponse(
        source_file=dest.name,
        doc_type=doc_type,
        num_chunks=len(chunks),
        output_path=str(out_path),
        preview=chunks[:3],
    )


@router.post("/ingest-directory", response_model=IngestDirectoryResponse, tags=["Ingestion"])
def ingest_directory(request: IngestDirectoryRequest) -> IngestDirectoryResponse:
    """
    Batch-ingest every matching file already sitting in data/raw/<directory>.
    Use this for datasets you've already downloaded (e.g. OSHA severe injury
    CSVs) rather than uploading them one at a time.
    """
    settings = get_settings()
    service = _get_service()

    target_dir = settings.data_raw_dir / request.directory
    try:
        results = service.ingest_directory(
            directory=target_dir,
            doc_type=request.doc_type,
            file_extension=request.file_extension,
            text_columns=request.text_columns,
            id_column=request.id_column,
            max_rows_per_file=request.max_rows_per_file,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    per_file = []
    total_chunks = 0
    for filename, chunks in results:
        if chunks:
            service.save_chunks(chunks, request.doc_type, Path(filename).stem)
        per_file.append(FileIngestSummary(source_file=filename, num_chunks=len(chunks)))
        total_chunks += len(chunks)

    return IngestDirectoryResponse(
        files_processed=len(results),
        total_chunks=total_chunks,
        output_dir=str(settings.data_processed_dir / "ingested_chunks" / request.doc_type),
        per_file=per_file,
    )


@router.get("/status", response_model=IngestionStatusResponse, tags=["Ingestion"])
def ingestion_status() -> IngestionStatusResponse:
    """Summary of everything ingested so far: doc types, document count, chunk count."""
    service = _get_service()
    return IngestionStatusResponse(**service.status())