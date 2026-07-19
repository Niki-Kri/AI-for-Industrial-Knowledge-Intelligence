"""
Expert Copilot service — Retrieval-Augmented Generation over plant documents.

Pipeline: operator question -> semantic search (EmbeddingService) for the
most relevant chunks -> those chunks are fed to a local LLM (Ollama) as
grounding context -> LLM answers using only that context -> answer +
source citations are returned together, mirroring the frontend's
"RAG Verified" chat bubble with its "Sources Found" panel.

Fully local/free per the project's existing tech-stack decision: no paid
API keys, generation runs through Ollama (see app/core/config.py for
ollama_base_url / ollama_model).

GROUNDING STRATEGY
-------------------
If semantic search returns nothing above a minimum similarity threshold,
the LLM is not called at all — the response says so plainly rather than
letting the model improvise an ungrounded answer. This matters more here
than in a general chatbot: a wrong pressure limit or shutdown threshold
is a safety issue, not just an inconvenience.
"""

from typing import List, Optional

import requests

from app.models.copilot_schemas import CopilotSource
from app.services.embedding_service import EmbeddingService

MIN_SIMILARITY_TO_ANSWER = 0.2

SYSTEM_PROMPT = (
    "You are IndusIntel Copilot, an expert assistant for industrial plant operators. "
    "Answer the operator's question using ONLY the provided document excerpts below. "
    "If the excerpts don't contain enough information to answer confidently, say so plainly "
    "instead of guessing. Keep answers concise and cite specific values (pressures, "
    "temperatures, procedure steps) exactly as they appear in the excerpts. Do not invent "
    "numbers or procedures that aren't in the excerpts."
)


class OllamaConnectionError(RuntimeError):
    """Raised when the Ollama server can't be reached, so the router can
    turn this into a clean HTTP 503 instead of an unhandled exception."""


class CopilotService:
    def __init__(self, embedding_service: EmbeddingService, ollama_base_url: str, ollama_model: str):
        self.embedding_service = embedding_service
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.ollama_model = ollama_model

    def _build_prompt(self, query: str, sources: List[CopilotSource]) -> str:
        context_blocks = []
        for i, s in enumerate(sources, start=1):
            page_note = f", page {s.page_number}" if s.page_number else ""
            context_blocks.append(f"[Excerpt {i} — {s.source_file}{page_note}]\n{s.snippet}")
        context = "\n\n".join(context_blocks)

        return (
            f"{SYSTEM_PROMPT}\n\n"
            f"--- DOCUMENT EXCERPTS ---\n{context}\n--- END EXCERPTS ---\n\n"
            f"Operator's question: {query}\n\n"
            f"Answer:"
        )

    def _call_ollama(self, prompt: str) -> str:
        try:
            response = requests.post(
                f"{self.ollama_base_url}/api/generate",
                json={"model": self.ollama_model, "prompt": prompt, "stream": False},
                timeout=120,
                # Explicitly bypass any system/corporate proxy for this call.
                # requests respects HTTP_PROXY/HTTPS_PROXY env vars by default,
                # which on some Windows machines routes even localhost traffic
                # through a proxy and breaks local Ollama calls that work fine
                # from tools (like PowerShell's Invoke-RestMethod) that don't
                # apply proxy settings the same way.
                proxies={"http": "", "https": ""},
            )
            response.raise_for_status()
        except requests.exceptions.RequestException as exc:
            raise OllamaConnectionError(
                f"Could not reach Ollama at {self.ollama_base_url} — is `ollama serve` running "
                f"and has `ollama pull {self.ollama_model}` been run? "
                f"Underlying error: {type(exc).__name__}: {exc}"
            ) from exc

        return response.json().get("response", "").strip()

    def ask(self, query: str, top_k: int = 4, doc_type: Optional[str] = None) -> dict:
        matches = self.embedding_service.search(query=query, top_k=top_k, doc_type=doc_type)
        relevant = [m for m in matches if m["similarity"] >= MIN_SIMILARITY_TO_ANSWER]

        if not relevant:
            return {
                "query": query,
                "answer": (
                    "I couldn't find anything in the indexed documents that addresses this "
                    "question. Try rephrasing, or confirm the relevant document has been "
                    "ingested and embedded (see /api/ingestion and /api/embedding)."
                ),
                "sources": [],
                "model_used": self.ollama_model,
                "grounded": False,
            }

        sources = [
            CopilotSource(
                chunk_id=m["chunk_id"],
                doc_id=m["doc_id"],
                doc_type=m["doc_type"],
                source_file=m["source_file"],
                page_number=m["page_number"],
                snippet=m["text"],
                similarity=m["similarity"],
            )
            for m in relevant
        ]

        prompt = self._build_prompt(query, sources)
        answer = self._call_ollama(prompt)

        return {
            "query": query,
            "answer": answer,
            "sources": sources,
            "model_used": self.ollama_model,
            "grounded": True,
        }