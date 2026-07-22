"""
IndusIntel Backend — Main Application Entrypoint
==================================================

This is the FastAPI app factory. It wires together:
  - CORS (so the frontend HTML/JS can call this API from a different port)
  - Config (from app/core/config.py, loaded from .env)
  - Routers (added here as we build each feature: ingestion, copilot, assets, RCA)
  - Startup/shutdown events (e.g. warming up embedding model, checking Ollama is alive)

HOW TO RUN THIS FILE
---------------------
1. Make sure you've completed setup first (see backend/README.md):
     cd backend
     python -m venv venv
     source venv/bin/activate          # Windows: venv\\Scripts\\activate
     pip install -r requirements.txt
     cp .env.example .env

2. Start the dev server (auto-reloads on code changes):
     uvicorn app.main:app --reload --port 8000

3. Open your browser to confirm it's alive:
     http://localhost:8000/health
     http://localhost:8000/docs      <- interactive Swagger UI (auto-generated)

At this stage only the health check route is real — ingestion, copilot, and
RCA routers will be added in later files as we build them.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


from app.core.config import get_settings

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    description="AI-powered Industrial Knowledge Intelligence platform — "
    "unified asset & operations brain for IndusIntel.",
    version="0.1.0",
)

# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------
# The frontend (code.html files / any dev server serving them, e.g. Vite on
# localhost:5173 or a plain `python -m http.server`) runs on a different
# origin/port than this API. Without CORS enabled, browser fetch() calls from
# the frontend to this backend would be blocked.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["System"])
def health_check() -> dict:
    """
    Simple liveness probe.

    Hit this from your browser or curl to confirm the server is running:
        curl http://localhost:8000/health
    """
    return {
        "status": "ok",
        "app": settings.app_name,
        "environment": settings.environment,
    }


@app.get("/", tags=["System"])
def root() -> dict:
    """Landing route — points people to the interactive API docs."""
    return {
        "message": f"{settings.app_name} API is running.",
        "docs": "/docs",
        "health": "/health",
    }


# ---------------------------------------------------------------------------
# Routers (added incrementally as we build each subsystem)
# ---------------------------------------------------------------------------
from app.routers import rul  # noqa: E402  (import after app/settings setup, matches existing style)

app.include_router(rul.router, prefix="/api/rul", tags=["RUL Prediction"])

from app.routers import ingestion
app.include_router(ingestion.router, prefix="/api/ingestion", tags=["Ingestion"])

from app.routers import embedding
app.include_router(embedding.router, prefix="/api/embedding", tags=["Embedding"])

from app.routers import copilot
app.include_router(copilot.router, prefix="/api/copilot", tags=["Copilot"])

from app.routers import knowledge_graph
app.include_router(knowledge_graph.router, prefix="/api/knowledge-graph", tags=["Knowledge Graph"])

# Still to come, added the same way as above once each is built:
#
#   from app.routers import assets, rca
#   app.include_router(assets.router, prefix="/api/assets", tags=["Assets"])
#   app.include_router(rca.router, prefix="/api/rca", tags=["RCA"])
#
# Left commented out until those files exist, so this file runs standalone today.


# ---------------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------------
from app.services.knowledge_graph_service import close_knowledge_graph_service


@app.on_event("shutdown")
def shutdown_event() -> None:
    """Closes the Neo4j driver connection pool cleanly, if the Knowledge
    Graph service was ever initialized during this run."""
    close_knowledge_graph_service()
    
    
    from app.routers import knowledge_graph
app.include_router(knowledge_graph.router, prefix="/api/knowledge-graph", tags=["Knowledge Graph"])

from app.routers import rca
app.include_router(rca.router, prefix="/api/rca", tags=["RCA"])

# Still to come, added the same way as above once each is built:
#
#   from app.routers import assets
#   app.include_router(assets.router, prefix="/api/assets", tags=["Assets"])
#
# Left commented out until this file exists, so this file runs standalone today.