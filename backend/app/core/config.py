"""
Centralized configuration for the IndusIntel backend.

All environment-specific values (paths, model names, ports, secrets) live
here, loaded from a `.env` file at the project root (backend/.env). This
means:
  - No hardcoded paths/API keys scattered across the codebase.
  - Easy to switch between local dev / teammate's machine / demo laptop by
    just changing .env, not code.

USAGE ELSEWHERE IN THE CODEBASE
--------------------------------
    from app.core.config import get_settings
    settings = get_settings()
    print(settings.ollama_base_url)

`get_settings()` is cached (see @lru_cache) so the .env file is only read
once per process, not on every call.

SETUP REQUIRED BEFORE FIRST RUN
--------------------------------
    cd backend
    cp .env.example .env
    # then edit .env if you want non-default paths/models
"""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/ directory (two levels up from this file: app/core/config.py -> backend/)
BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent


class Settings(BaseSettings):
    # -- General -----------------------------------------------------------
    app_name: str = "IndusIntel"
    environment: str = "development"

    # -- CORS ----------------------------------------------------------------
    # Stored as a raw string field (pydantic-settings tries to JSON-decode
    # List[...] fields sourced from .env, which breaks on plain values like
    # "*" or comma-separated origins). We parse it ourselves via the
    # `cors_origins` property below instead.
    #
    # In .env:  CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5500
    #      or:  CORS_ORIGINS=*
    cors_origins_raw: str = Field(default="*", validation_alias="CORS_ORIGINS")

    @property
    def cors_origins(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins_raw.split(",") if origin.strip()]

    # -- Storage / data paths ------------------------------------------------
    # Points at the data/raw folder you already populated (cmapss, mimii, etc.)
    data_raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    data_processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    vector_store_dir: Path = BACKEND_ROOT / "storage" / "vector_store"
    uploads_dir: Path = BACKEND_ROOT / "storage" / "uploads"

    # -- Trained models ---------------------------------------------------------
    # Points at the project-root models/ folder produced by the training
    # scripts in notebooks/ (e.g. cmapss_fd001_rf_baseline.py). Kept as the
    # single source of truth rather than copying model files into backend/,
    # so retraining and serving always use the same file with no manual sync.
    models_dir: Path = PROJECT_ROOT / "models"

    # -- Local LLM (Ollama) ---------------------------------------------------
    # Install Ollama from https://ollama.com, then:
    #   ollama pull llama3.1
    # Ollama serves a local REST API by default at this URL — no API key needed.
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:7b"

    # -- Embeddings (local, free — no API key needed) -------------------------
    # sentence-transformers downloads this model once (~80MB) on first use.
    embedding_model_name: str = "all-MiniLM-L6-v2"

    # -- Knowledge Graph (Neo4j) ------------------------------------------------
    # Run via the docker-compose.yml at the project root:
    #   docker compose up -d
    # Defaults below match that compose file's NEO4J_AUTH out of the box.
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "indusintel123"

    # -- Server ----------------------------------------------------------------
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (reads .env only once per process)."""
    settings = Settings()
    # Ensure local storage directories exist so later code can write into
    # them without every module needing its own mkdir logic.
    settings.vector_store_dir.mkdir(parents=True, exist_ok=True)
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    return settings