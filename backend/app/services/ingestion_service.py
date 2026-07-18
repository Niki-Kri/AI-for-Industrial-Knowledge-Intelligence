"""
Document ingestion service — extracts text from source documents (PDFs,
CSV rows) and splits it into overlapping chunks ready for embedding.

Kept separate from the embedding/vector-store step (a future service) so
ingestion can be tested and re-run independently: chunk JSON is written to
disk under data/processed/ingested_chunks/, and the embedding step will
read from there rather than re-parsing source PDFs/CSVs every time.

CHUNKING STRATEGY
------------------
Word-count based with overlap, not character-based — keeps chunk boundaries
on whole words and gives a reasonably predictable token count for the
downstream embedding model (all-MiniLM-L6-v2, ~256 token context). Overlap
preserves context across a chunk boundary so a fact split across two chunks
is still findable from either one.
"""

import json
import re
from pathlib import Path
from typing import List, Optional

import pdfplumber

from app.models.ingestion_schemas import DocumentChunk

CHUNK_WORDS = 180
CHUNK_OVERLAP_WORDS = 30

# Columns commonly present in incident/report-style CSVs whose average
# value length suggests free text rather than a code/category/number.
_MIN_AVG_LEN_FOR_TEXT_COLUMN = 25


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _chunk_words(text: str) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = start + CHUNK_WORDS
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = end - CHUNK_OVERLAP_WORDS
    return chunks


def _detect_text_columns(fieldnames: List[str], sample_rows: List[dict]) -> List[str]:
    """Pick columns whose values are, on average, long enough to be prose
    rather than IDs/categories/numbers. Used only when the caller doesn't
    explicitly specify text_columns."""
    candidates = []
    for col in fieldnames:
        lengths = [len(str(row.get(col, ""))) for row in sample_rows]
        avg_len = sum(lengths) / len(lengths) if lengths else 0
        if avg_len >= _MIN_AVG_LEN_FOR_TEXT_COLUMN:
            candidates.append(col)
    return candidates


class IngestionService:
    def __init__(self, output_root: Path):
        self.output_root = output_root
        self.output_root.mkdir(parents=True, exist_ok=True)

    # -- PDF ingestion --------------------------------------------------
    def ingest_pdf(self, path: Path, doc_type: str) -> List[DocumentChunk]:
        doc_id = path.stem
        chunks: List[DocumentChunk] = []

        with pdfplumber.open(str(path)) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                page_text = _normalize_whitespace(page.extract_text() or "")
                if not page_text:
                    continue
                for chunk_index, piece in enumerate(_chunk_words(page_text)):
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{doc_id}_p{page_num}_c{chunk_index}",
                            doc_id=doc_id,
                            doc_type=doc_type,
                            source_file=path.name,
                            page_number=page_num,
                            chunk_index=chunk_index,
                            text=piece,
                            char_count=len(piece),
                        )
                    )
        return chunks

    # -- CSV ingestion ----------------------------------------------------
    def ingest_csv(
        self,
        path: Path,
        doc_type: str,
        text_columns: Optional[List[str]] = None,
        id_column: Optional[str] = None,
        max_rows: Optional[int] = None,
    ) -> List[DocumentChunk]:
        import csv

        chunks: List[DocumentChunk] = []

        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            rows = list(reader)

        if max_rows is not None:
            rows = rows[:max_rows]

        cols = text_columns or _detect_text_columns(fieldnames, rows[:200])
        if not cols:
            raise ValueError(
                f"No text_columns given and none could be auto-detected in {path.name}. "
                f"Available columns: {fieldnames}"
            )

        for row_index, row in enumerate(rows):
            row_id = row.get(id_column, str(row_index)) if id_column else str(row_index)
            combined = " ".join(str(row[c]).strip() for c in cols if row.get(c))
            combined = _normalize_whitespace(combined)
            if not combined:
                continue

            doc_id = f"{path.stem}_row{row_id}"
            for chunk_index, piece in enumerate(_chunk_words(combined)):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc_id}_c{chunk_index}",
                        doc_id=doc_id,
                        doc_type=doc_type,
                        source_file=path.name,
                        page_number=None,
                        chunk_index=chunk_index,
                        text=piece,
                        char_count=len(piece),
                    )
                )
        return chunks

    # -- Directory batch ingestion ----------------------------------------
    def ingest_directory(
        self,
        directory: Path,
        doc_type: str,
        file_extension: Optional[str] = None,
        text_columns: Optional[List[str]] = None,
        id_column: Optional[str] = None,
        max_rows_per_file: Optional[int] = None,
    ) -> List[tuple]:
        """Returns a list of (source_filename, chunks) tuples, one per file processed."""
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        extensions = [file_extension] if file_extension else [".pdf", ".csv"]
        results = []

        for ext in extensions:
            for file_path in sorted(directory.glob(f"*{ext}")):
                if ext == ".pdf":
                    chunks = self.ingest_pdf(file_path, doc_type)
                elif ext == ".csv":
                    chunks = self.ingest_csv(
                        file_path, doc_type, text_columns=text_columns,
                        id_column=id_column, max_rows=max_rows_per_file,
                    )
                else:
                    continue
                results.append((file_path.name, chunks))

        return results

    # -- Persistence --------------------------------------------------------
    def save_chunks(self, chunks: List[DocumentChunk], doc_type: str, source_stem: str) -> Path:
        """Writes chunks to data/processed/ingested_chunks/<doc_type>/<source_stem>.json"""
        out_dir = self.output_root / doc_type
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{source_stem}.json"

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump([c.model_dump() for c in chunks], f, indent=2)

        return out_path

    def status(self) -> dict:
        """Summarizes everything currently saved under output_root."""
        doc_types = []
        total_documents = 0
        total_chunks = 0

        if self.output_root.exists():
            for doc_type_dir in sorted(self.output_root.iterdir()):
                if not doc_type_dir.is_dir():
                    continue
                doc_types.append(doc_type_dir.name)
                for chunk_file in doc_type_dir.glob("*.json"):
                    total_documents += 1
                    with open(chunk_file, encoding="utf-8") as f:
                        total_chunks += len(json.load(f))

        return {
            "processed_doc_types": doc_types,
            "total_documents": total_documents,
            "total_chunks": total_chunks,
        }