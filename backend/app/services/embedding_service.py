"""
Embedding + vector store service.

Reads the chunk JSON files produced by the ingestion service
(data/processed/ingested_chunks/<doc_type>/*.json), embeds each chunk's text
with a local sentence-transformers model, and stores the vectors in a
persistent ChromaDB collection so they can be semantically searched later —
this is what the Copilot's RAG endpoint (built next) queries against.

Kept separate from ingestion so re-embedding (e.g. after switching models)
doesn't require re-parsing source PDFs/CSVs, and separate from the copilot
router so the embedding step can be triggered/tested independently.

MODEL LOADING
-------------
The embedding model (all-MiniLM-L6-v2, ~80MB) downloads from Hugging Face
on first use and is cached locally afterward — no API key needed, fully
local/free per the project's existing tech-stack decision. Loaded once and
cached in memory for the process lifetime (see @lru_cache on
get_embedding_service), same pattern as the RUL model service.
"""

import json
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import chromadb
from sentence_transformers import SentenceTransformer

# Kept comfortably under ChromaDB's internal max batch size (varies by
# installation, commonly a few thousand) so large source files (e.g. a
# full incident-report CSV with 100k+ rows) never hit that ceiling.
EMBED_BATCH_SIZE = 500


class EmbeddingService:
    """Wraps a sentence-transformers model and a persistent ChromaDB client.
    One instance is created and reused across requests (see
    get_embedding_service below)."""

    def __init__(self, chroma_dir: Path, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = self.client.get_or_create_collection(
            name="plant_documents",
            metadata={"hnsw:space": "cosine"},
        )

    # -- Indexing ------------------------------------------------------
    def embed_chunk_file(self, chunk_json_path: Path, progress_callback=None) -> int:
        """Reads one chunk JSON file (as produced by IngestionService.save_chunks),
        embeds every chunk's text, and upserts them into the collection.
        Returns the number of chunks embedded. Upsert is idempotent on
        chunk_id, so re-running this on the same file is safe.

        Processes in batches of EMBED_BATCH_SIZE rather than one giant
        encode()+upsert() call — necessary because ChromaDB rejects a
        single upsert above its internal max batch size (varies by
        installation, commonly a few thousand), and large source files
        (e.g. a full incident-report CSV with 100k+ rows) blow well past
        that. Batching also keeps memory bounded and lets a progress
        callback report incremental status on long-running files."""
        with open(chunk_json_path, encoding="utf-8") as f:
            chunks = json.load(f)

        if not chunks:
            return 0

        total = len(chunks)
        for start in range(0, total, EMBED_BATCH_SIZE):
            batch = chunks[start : start + EMBED_BATCH_SIZE]

            ids = [c["chunk_id"] for c in batch]
            texts = [c["text"] for c in batch]
            metadatas = [
                {
                    "doc_id": c["doc_id"],
                    "doc_type": c["doc_type"],
                    "source_file": c["source_file"],
                    "page_number": c["page_number"] if c["page_number"] is not None else -1,
                    "chunk_index": c["chunk_index"],
                }
                for c in batch
            ]

            embeddings = self.model.encode(texts, show_progress_bar=False).tolist()

            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
            )

            if progress_callback:
                progress_callback(min(start + EMBED_BATCH_SIZE, total), total)

        return total

    def embed_directory(self, ingested_chunks_dir: Path) -> dict:
        """Walks every <doc_type>/*.json under the ingested_chunks output
        directory and embeds each one. Returns a summary dict."""
        if not ingested_chunks_dir.exists():
            raise FileNotFoundError(f"Directory not found: {ingested_chunks_dir}")

        per_file = []
        total_chunks = 0
        for doc_type_dir in sorted(ingested_chunks_dir.iterdir()):
            if not doc_type_dir.is_dir():
                continue
            for chunk_file in sorted(doc_type_dir.glob("*.json")):
                rel_path = str(chunk_file.relative_to(ingested_chunks_dir))

                def _log_progress(done: int, total: int, _rel_path=rel_path) -> None:
                    print(f"[embedding] {_rel_path}: {done}/{total} chunks", flush=True)

                count = self.embed_chunk_file(chunk_file, progress_callback=_log_progress)
                per_file.append({"file": rel_path, "num_chunks": count})
                total_chunks += count

        return {"files_embedded": len(per_file), "total_chunks": total_chunks, "per_file": per_file}

    # -- Querying ------------------------------------------------------
    def search(self, query: str, top_k: int = 5, doc_type: Optional[str] = None) -> List[dict]:
        """Semantic search: embeds the query and returns the top_k most
        similar chunks, optionally filtered to one doc_type."""
        query_embedding = self.model.encode([query]).tolist()

        where = {"doc_type": doc_type} if doc_type else None
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            where=where,
        )

        matches = []
        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for chunk_id, text, meta, distance in zip(ids, documents, metadatas, distances):
            matches.append({
                "chunk_id": chunk_id,
                "text": text,
                "doc_id": meta["doc_id"],
                "doc_type": meta["doc_type"],
                "source_file": meta["source_file"],
                "page_number": meta["page_number"] if meta["page_number"] != -1 else None,
                "similarity": round(1 - distance, 4),  # cosine distance -> similarity
            })
        return matches

    def collection_stats(self) -> dict:
        return {"total_vectors": self.collection.count()}


@lru_cache
def get_embedding_service() -> EmbeddingService:
    """Return a cached EmbeddingService, loading the model and opening the
    ChromaDB store only on first call. FastAPI route handlers depend on
    this via Depends(get_embedding_service)."""
    from app.core.config import get_settings

    settings = get_settings()
    return EmbeddingService(chroma_dir=settings.vector_store_dir)