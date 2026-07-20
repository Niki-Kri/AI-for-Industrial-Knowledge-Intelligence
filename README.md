# IndustrialMind — AI-Powered Industrial Knowledge Intelligence Platform

> *Because the answer already exists somewhere in your organisation. You just can't find it.*

![Status](https://img.shields.io/badge/status-hackathon%20prototype-orange)
![Backend](https://img.shields.io/badge/backend-FastAPI-009688)
![Frontend](https://img.shields.io/badge/frontend-HTML%20%2F%20TailwindCSS-38BDF8)
![LLM](https://img.shields.io/badge/LLM-Ollama%20(local)-9333EA)
![License](https://img.shields.io/badge/hackathon-ET%20AI%20Hackathon%202026-black)

---

## About

**IndustrialMind (IndusIntel)** is an AI platform that unifies scattered industrial knowledge — maintenance logs, safety incident reports, inspection sheets, and OEM sensor data — into one searchable, conversational system.

Instead of a maintenance engineer digging through 7–12 disconnected systems to answer a simple question, IndusIntel lets them **ask in plain language and get a cited answer**, while also:
- Predicting **Remaining Useful Life (RUL)** of equipment from sensor data (trained on NASA C-MAPSS turbofan data)
- Powering an **Expert Copilot** that retrieves relevant document chunks and answers using a local LLM (Ollama) — fully offline, no paid API keys
- Ingesting real documents (PDFs, CSVs) — e.g. safety incident logs — into a searchable vector index

Built for **ET AI Hackathon 2026 — Problem Statement 8: AI for Industrial Knowledge Intelligence**.

---

## Repository Structure

```
AI-for-Industrial-Knowledge-Intelligence/
├── backend/                        FastAPI backend (the real, working service)
│   ├── app/
│   │   ├── main.py                 FastAPI app factory — CORS, routers, /health
│   │   ├── core/
│   │   │   └── config.py           Centralized settings, loaded from .env
│   │   ├── routers/                API endpoints
│   │   │   ├── rul.py              RUL prediction endpoints
│   │   │   ├── ingestion.py        Document upload & batch ingestion
│   │   │   ├── embedding.py        Embedding + semantic search over ChromaDB
│   │   │   └── copilot.py          RAG-based Expert Copilot (POST /api/copilot/ask)
│   │   ├── services/                Business logic behind each router
│   │   ├── models/                  Pydantic request/response schemas
│   ├── requirements.txt
│   ├── .env.example
│   └── README.md                   Backend-specific setup guide
│
├── Frontend/
│   └── index.html                  IndusIntel UI (Tailwind CSS) — dashboard, Copilot
│                                    chat, RUL views; calls the FastAPI backend
│
├── notebooks/
│   ├── cmapss_fd001_eda.py         Exploratory data analysis on C-MAPSS FD001
│   ├── cmapss_fd001_rf_baseline.py Trains the Random Forest RUL baseline model
│   └── outputs/                    Generated EDA & model evaluation plots
│
├── models/
│   └── cmapss_fd001_rf_baseline.pkl   Trained RUL model, served by backend/app/routers/rul.py
│
├── data/
│   └── processed/
│       ├── cmapss_fd001_train_labeled.csv         Labeled training data for the RUL model
│       └── ingested_chunks/
│           └── safety_incident/
│               └── January2015toOctober2025.json  Chunked safety incident data (ingestion output)
│
└── README.md                       You are here
```

---

## What This Platform Can Do (Today vs. Planned)

| Capability | Status | Where it lives |
|---|---|---|
| **RUL Prediction** — predict Remaining Useful Life of turbofan-style equipment from sensor readings | ✅ Working | `backend/app/routers/rul.py`, model in `models/` |
| **Document Ingestion** — upload/batch-ingest PDFs & CSVs into chunked JSON | ✅ Working | `backend/app/routers/ingestion.py` → `data/processed/ingested_chunks/` |
| **Semantic Search / Embeddings** — embed ingested chunks into ChromaDB, run similarity search | ✅ Working | `backend/app/routers/embedding.py` |
| **Expert Copilot (RAG chat)** — ask a question, get a cited answer from a local LLM (Ollama) | ✅ Working | `backend/app/routers/copilot.py` |
| **Frontend Dashboard** — Copilot chat, asset views, upload UI | ✅ Working (static HTML/Tailwind) | `Frontend/index.html` |
| Knowledge Graph (equipment ↔ procedures ↔ incidents ↔ regulations) | 🔲 Planned | — |
| Compliance gap detection (OISD, Factories Act) | 🔲 Planned | — |
| P&ID computer-vision parsing | 🔲 Planned | — |
| Mobile / offline field app | 🔲 Planned | — |

---

## How It's Built

```
┌─────────────────────────────────────────────────────────────┐
│                        DATA SOURCES                         │
│   C-MAPSS sensor data · Safety incident logs · PDFs/CSVs    │
└──────────────────────────┬──────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│              INGESTION LAYER  (backend/app/routers/ingestion.py)
│   PDF/CSV parsing (pdfplumber, pypdf, pandas) → chunking     │
│   Output: data/processed/ingested_chunks/<doc_type>/*.json  │
└──────────────────────────┬──────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│         EMBEDDING + VECTOR STORE  (routers/embedding.py)     │
│   sentence-transformers (all-MiniLM-L6-v2) + ChromaDB        │
└──────────────────────────┬──────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│            EXPERT COPILOT — RAG  (routers/copilot.py)        │
│   Retrieves top-k chunks → local LLM via Ollama generates    │
│   a grounded, cited answer                                   │
└──────────────────────────┬──────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│               RUL PREDICTION  (routers/rul.py)                │
│   RandomForest model trained on C-MAPSS FD001                │
│   (see notebooks/cmapss_fd001_rf_baseline.py)                 │
└──────────────────────────┬──────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                     USER INTERFACE                           │
│         Frontend/index.html — dashboard + Copilot chat       │
└─────────────────────────────────────────────────────────────┘
```

### Core Technology Stack

| Layer | Technology | Notes |
|---|---|---|
| Backend API | FastAPI (Python) | `backend/app/main.py` |
| Document parsing | pypdf, pdfplumber, python-docx, openpyxl, pandas | `backend/requirements.txt` |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) | Free, local, no API key |
| Vector store | ChromaDB | Local, file-based |
| LLM / RAG generation | Ollama (local, e.g. `qwen2.5:7b` / `llama3.1`) | No paid API keys required |
| RUL model | scikit-learn RandomForest | Trained in `notebooks/cmapss_fd001_rf_baseline.py` |
| Frontend | HTML + Tailwind CSS (CDN) | `Frontend/index.html` |
| Config | pydantic-settings via `.env` | `backend/app/core/config.py` |

---

## Datasets & Reference Sources

| Dataset | Source | Used For | Status in this repo |
|---|---|---|---|
| **NASA C-MAPSS FD001** (Turbofan Engine Degradation) | [Kaggle](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps) | Training the RUL prediction model | ✅ Processed — `data/processed/cmapss_fd001_train_labeled.csv`, model in `models/cmapss_fd001_rf_baseline.pkl` |
| **Safety Incident Records (Jan 2015 – Oct 2025)** | Internal / sample corpus | Document ingestion → RAG Copilot | ✅ Ingested — `data/processed/ingested_chunks/safety_incident/January2015toOctober2025.json` |
| **AI4I 2020 Predictive Maintenance Dataset** | [UCI Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) | Failure classification | 🔲 Planned |
| **OISD Standards** (Oil Industry Safety Directorate) | [oisd.gov.in](https://www.oisd.gov.in/en-in/oisd-standards-list) | Compliance mapping | 🔲 Reference only |
| **Factories Act, 1948** (Government of India) | [labour.gov.in](https://www.labour.gov.in/sites/default/files/TheFactoriesAct1948.pdf) | Compliance mapping | 🔲 Reference only |

### RUL Model — EDA & Evaluation (`notebooks/outputs/`)

Generated by `notebooks/cmapss_fd001_eda.py` and `notebooks/cmapss_fd001_rf_baseline.py`:

| Plot | File |
|---|---|
| Engine lifetime distribution | `notebooks/outputs/01_lifetime_distribution.png` |
| Sensor trends for a single engine | `notebooks/outputs/02_sensor_trends_single_engine.png` |
| Sensor readings vs. RUL | `notebooks/outputs/03_sensor_vs_rul.png` |
| Predicted vs. actual RUL | `notebooks/outputs/04_rul_predictions_vs_actual.png` |
| Feature importance (Random Forest) | `notebooks/outputs/05_feature_importance.png` |

![Lifetime Distribution](notebooks/outputs/01_lifetime_distribution.png)
![Sensor vs RUL](notebooks/outputs/03_sensor_vs_rul.png)
![Predicted vs Actual RUL](notebooks/outputs/04_rul_predictions_vs_actual.png)
![Feature Importance](notebooks/outputs/05_feature_importance.png)

---

## Getting Started

### 1. Backend (FastAPI)

```bash
cd backend

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Create your local env file
cp .env.example .env              # Windows: copy .env.example .env

# Install Ollama (local LLM runtime) — https://ollama.com/download
# then pull a model (downloads ~4-5GB once)
ollama pull llama3.1

# Run the server
uvicorn app.main:app --reload --port 8000
```

Check it's alive:
- `http://localhost:8000/health` → `{"status": "ok", ...}`
- `http://localhost:8000/docs` → interactive Swagger UI for every endpoint (RUL, Ingestion, Embedding, Copilot)

### 2. Frontend

`Frontend/index.html` is a static Tailwind-based UI. Serve it with any static server and point it at the backend (CORS is open by default in `.env.example`):

```bash
cd Frontend
python -m http.server 5500
# open http://localhost:5500
```

### 3. Typical workflow end-to-end

1. **Ingest** a document → `POST /api/ingestion/upload` or `/api/ingestion/ingest-directory`
2. **Embed** the ingested chunks → `POST /api/embedding/build`
3. **Ask** the Copilot a question → `POST /api/copilot/ask`
4. **Predict RUL** for an asset → `POST /api/rul/predict` or `/api/rul/predict/batch`

Full request/response schemas are available at `/docs` once the backend is running.

---

## Implementation Roadmap

### Phase 1 — Foundation ✅ (done for hackathon)
- FastAPI scaffold, config, CORS
- Document ingestion pipeline (PDF/CSV → chunked JSON)
- Embedding + ChromaDB vector store, semantic search
- RAG-based Expert Copilot endpoint (local LLM via Ollama)
- RUL prediction model trained and served via API
- Working frontend dashboard

### Phase 2 — Knowledge Graph (Next)
- Knowledge graph layer linking equipment, procedures, incidents, and regulations
- Cross-document relationship enrichment
- CMMS connector for maintenance work order data

### Phase 3 — Intelligent Agents
- Maintenance Intelligence & RCA Agent
- Compliance Intelligence Agent with regulatory mapping (OISD, Factories Act)

### Phase 4 — Field Deployment
- Mobile interface for field technicians (offline-capable)
- Role-based access control
- QMS / ERP integrations
- Benchmarking against domain-expert baseline

---

## Who Benefits

- **Maintenance Teams** — Get the right information at the right time, on the device they're holding
- **Safety Officers** — Surface failure patterns before they become incidents
- **Compliance Teams** — Stop scrambling for audit evidence at the last minute
- **Plant Management** — Reduce unplanned downtime by connecting the dots across systems
- **The Organisation** — Retain institutional knowledge that would otherwise walk out the door

---

## Deliverables (Hackathon Scope)

- [x] Working backend (ingestion, embedding, RAG copilot, RUL prediction)
- [x] Working frontend dashboard
- [x] Trained RUL model with EDA + evaluation plots
- [ ] Architecture diagram (polished)
- [ ] Presentation deck
- [ ] Demo video (end-to-end query walkthrough)

---

*Built for the ET AI Hackathon 2026 — Problem Statement 8: AI for Industrial Knowledge Intelligence.*
