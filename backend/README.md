# IndusIntel Backend

FastAPI backend for the "AI for Industrial Knowledge Intelligence" platform.
Fully local/free stack: no paid API keys required (sentence-transformers for
embeddings, Ollama for local LLM generation).

## File location

```
AI-for-Industrial-Knowledge-Intelligence/
└── backend/
    ├── app/
    │   ├── main.py            <- FastAPI app, run this
    │   ├── core/
    │   │   └── config.py      <- all settings, reads .env
    │   ├── routers/           <- API endpoints (added in later files)
    │   ├── services/          <- business logic (added in later files)
    │   └── models/            <- Pydantic schemas (added in later files)
    ├── requirements.txt
    ├── .env.example
    └── README.md              <- you are here
```

## One-time setup

```bash
cd backend

# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create your local env file
cp .env.example .env              # Windows: copy .env.example .env

# 4. Install Ollama (local LLM runtime) — https://ollama.com/download
#    Then pull a model (this downloads ~4-5GB once):
ollama pull llama3.1
```

## Running the server

```bash
cd backend
source venv/bin/activate          # if not already active
uvicorn app.main:app --reload --port 8000
```

Then check:
- http://localhost:8000/health — should return `{"status": "ok", ...}`
- http://localhost:8000/docs — interactive Swagger UI for all endpoints

## What's in this scaffold right now

Only the health-check route is functional today. This first file establishes:
- The FastAPI app factory (`app/main.py`)
- Centralized config loaded from `.env` (`app/core/config.py`)
- Folder structure for routers/services/models we'll fill in next
- Requirements pinned to versions known to work together

## What comes next (future files, one at a time)

1. Data loaders/EDA notebooks for CMAPSS, MIMII, OSHA, naval propulsion datasets
2. Document ingestion pipeline (PDF/P&ID parsing → entities → knowledge graph)
3. Embedding + vector store service (ChromaDB, using `EMBEDDING_MODEL_NAME`)
4. RAG copilot endpoint (`/api/copilot/ask`) — talks to Ollama for generation
5. Asset Explorer + Maintenance RCA endpoints backing the existing frontend HTML

## Troubleshooting

- **`ModuleNotFoundError`**: make sure your venv is activated and you ran
  `pip install -r requirements.txt` inside it.
- **Port 8000 already in use**: run with a different port, e.g.
  `uvicorn app.main:app --reload --port 8001`, and update `API_PORT` in `.env`.
- **Ollama connection refused** (only matters once we build the copilot step):
  make sure `ollama serve` is running (it usually auto-starts after install).