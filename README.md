<div align="center">

# 🏭 IndusIntel
### AI for Industrial Knowledge Intelligence — Unified Asset & Operations Brain

*RAG-powered Expert Copilot · Knowledge Graph Asset Explorer · Predictive Maintenance (RUL) · Maintenance RCA Assistant*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Ollama](https://img.shields.io/badge/LLM-Ollama%20(local)-000000?logo=ollama&logoColor=white)](https://ollama.com/)
[![ChromaDB](https://img.shields.io/badge/Vector%20Store-ChromaDB-6d28d9)](https://www.trychroma.com/)
[![Neo4j](https://img.shields.io/badge/Graph-Neo4j-018bff?logo=neo4j&logoColor=white)](https://neo4j.com/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](#license)
[![Status](https://img.shields.io/badge/Status-Hackathon%20Prototype-orange)](#-build-status)

</div>

---

## 📌 Table of Contents

- [The Problem](#-the-problem)
- [What IndusIntel Does](#-what-indusintel-does)
- [Feature Tour](#-feature-tour)
- [Architecture](#-architecture)
- [System Flow](#-system-flow)
- [Tech Stack](#-tech-stack)
- [Repository Structure](#-repository-structure)
- [API Reference](#-api-reference)
- [Getting Started](#-getting-started)
- [Datasets](#-datasets)
- [Model Performance](#-model-performance)
- [Build Status](#-build-status)
- [Known Gotchas](#-known-gotchas--troubleshooting)
- [Roadmap](#-roadmap)
- [Impact](#-impact)
- [License](#license)

---

## 🎯 The Problem

> A 2024 McKinsey survey found professionals in asset-intensive industries spend an average of **35% of their working hours** searching for information, clarifying instructions, or recreating documents that already exist somewhere in the organisation.

Industrial plants don't lack data — they lack a single place to find it. A NASSCOM–EY study found the average large Indian plant operates across **7 to 12 disconnected document systems**: P&IDs in one place, work orders in another, SOPs in a third, inspection records in a fourth, regulatory filings scattered across email.

The cost is measurable:

| Signal | Impact |
|---|---|
| 🕐 Time lost searching for information | ~35% of working hours (McKinsey, 2024) |
| 🗂️ Disconnected document systems per plant | 7–12 (NASSCOM–EY) |
| ⚠️ Unplanned downtime tied to fragmented context | 18–22% (BIS Research) |
| 👴 Experienced engineers retiring within a decade | ~25% (knowledge cliff, India) |

This isn't a filing problem — it's a **safety, quality, and efficiency problem** that compounds every year it goes unsolved. Once an experienced engineer retires without their tacit knowledge ever being written down and indexed, it's gone for good.

**Challenge statement:** Build an AI-powered Industrial Knowledge Intelligence platform that ingests heterogeneous documents — engineering drawings, maintenance records, safety procedures, inspection reports, operating instructions — across structured and unstructured formats, and makes their collective intelligence **queryable, actionable, and continuously updated** at the point of need.

---

## 💡 What IndusIntel Does

IndusIntel turns every document a plant produces — PDFs, P&IDs, CSVs of incident reports, maintenance logs — into **one connected, queryable brain**. Instead of hunting across a dozen systems, an operator asks a question in plain English and gets a grounded, cited answer in seconds.

Of the five build areas suggested in the challenge, IndusIntel ships **working, end-to-end implementations of three**, and lays the **data foundation for a fourth**:

| Challenge Area | Status | What's Built |
|---|:---:|---|
| 🕸️ Universal Document Ingestion & Knowledge Graph Agent | ✅ Built | PDF/CSV ingestion → chunking → embedding → LLM entity extraction → Neo4j graph |
| 🤖 Expert Knowledge Copilot | ✅ Built | RAG chat, cited answers, similarity scores, source-chunk preview |
| 🔧 Maintenance Intelligence & RCA Agent | ✅ Built | Random Forest RUL model + guided RCA hypothesis → remediation workflow |
| 📋 Quality & Regulatory Compliance Intelligence | 🟡 Data-ready | 105k+ real OSHA incident records already ingested & embedded — natural next build |
| 📉 Lessons Learned & Failure Intelligence Engine | 🟡 Data-ready | Same ingestion/embedding pipeline reusable directly |

---

## 🧩 Feature Tour

### 📊 Unified Dashboard
- Live KPI tiles — Overall Equipment Effectiveness, Document Throughput, Predicted Downtime Risk
- **AI Insight Feed** — predictive warnings, procedure optimisations, safety violations, each deep-linking into Copilot / RCA
- **Asset Health table** — live Predicted RUL per asset, powered by a real call to the trained model (not mocked)
- Document Ingestion Pipeline panel — per-category counts + progress bar
- Global Emergency Stop with full shutdown sequence + system logs terminal

### 🤖 Expert Copilot — RAG Chat
- Real Retrieval-Augmented Generation: query → semantic search → grounded LLM answer → cited sources
- **Safety-first grounding** — if nothing clears the similarity threshold, the LLM is never called; the Copilot says "I don't know" instead of guessing a pressure limit
- **Sources Found** panel — every answer links back to the exact retrieved chunk, similarity score, page number, doc type
- 100% local & free — no paid LLM API calls anywhere in the stack (Ollama + sentence-transformers)

### 🕸️ Asset Explorer — Knowledge Graph
- Search entities: `EQUIPMENT`, `PARAMETER`, `REGULATION`, `PERSON`, `DATE`, `LOCATION`, `ORGANIZATION`
- Full entity detail — every relationship (incoming/outgoing) + every source document it was mentioned in
- Interactive graph canvas — select an entity, see its neighbours, click to re-center
- Live graph-wide stats (entity count, relationship count)

### 🔍 Maintenance RCA Assistant
1. **Telemetry Audit** — auto-summarised sensor readings for the alert
2. **Fault Hypothesis** — AI-ranked failure modes with match confidence, operator confirms symptoms
3. **Remediation & Compliance** *(unlocks after step 2)* — generates a lockout-tagout directive, ready for compliance export
- Historical Pattern Correlation — seasonal/environmental failure correlations, MTTR baselines, matches against past failure events
- Automated Compliance Evidence generator — ISO-55001-style audit bundle (PDF/LOG/CSV)

### 📈 Predictive Maintenance — RUL Model
- Random Forest regression on **NASA C-MAPSS FD001** turbofan degradation data
- RUL capped at 125 cycles during training (standard C-MAPSS practice)
- Scored with the **official NASA asymmetric scoring function** — penalises late/overconfident predictions harder than early ones
- Served live over REST (single + batch prediction)

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     FRONTEND (single-file HTML)                  │
│   Dashboard · Expert Copilot · Asset Explorer · Maintenance RCA  │
└───────────────────────────────┬───────────────────────────────────┘
                                 │ REST (fetch)
┌───────────────────────────────▼───────────────────────────────────┐
│                        FastAPI BACKEND                            │
│  ┌───────────┐ ┌────────────┐ ┌───────────┐ ┌──────────────────┐ │
│  │  RUL API  │ │ Ingestion  │ │ Embedding │ │ Copilot + KG API  │ │
│  └─────┬─────┘ └─────┬──────┘ └─────┬─────┘ └────────┬──────────┘ │
└────────┼──────────────┼──────────────┼────────────────┼───────────┘
         │              │              │                │
   ┌─────▼─────┐  ┌─────▼──────┐ ┌─────▼──────┐  ┌──────▼───────┐
   │  sklearn  │  │ pdfplumber │ │  ChromaDB  │  │    Neo4j     │
   │  RF model │  │  + csv     │ │  (vectors) │  │ (graph store)│
   └───────────┘  └────────────┘ └─────┬──────┘  └──────┬───────┘
                                        │                │
                                  ┌─────▼────────────────▼─────┐
                                  │   Ollama (local LLM) +      │
                                  │   sentence-transformers     │
                                  └──────────────────────────────┘
```

**Design principle:** fully local, fully free. No paid API keys anywhere — generation runs on a local Ollama model, embeddings run on a local sentence-transformers model, and the vector/graph stores are self-hosted.

---

## 🔄 System Flow

```mermaid
flowchart LR
    A[📄 Upload PDF/CSV] --> B[Chunk\n~180 words + overlap]
    B --> C[Embed\nsentence-transformers]
    B --> D[Extract entities\nlocal LLM]
    C --> E[(ChromaDB\nvector store)]
    D --> F[(Neo4j\nknowledge graph)]
    E --> G{Operator asks\na question}
    G --> H[Semantic search\ntop-k chunks]
    H --> I{Similarity ≥\nthreshold?}
    I -- No --> J["I couldn't find that\nin the indexed docs"]
    I -- Yes --> K[LLM answers\nfrom retrieved context]
    K --> L[✅ Cited answer\n+ source links]
    F --> M[Asset Explorer\ngraph queries]
    N[📡 Sensor readings] --> O[Random Forest\nRUL model]
    O --> P[Predicted RUL]
    P --> Q[Dashboard +\nRCA prioritisation]
```

| Step | What happens |
|---|---|
| **1. Ingest** | PDF/CSV → page-aware text extraction → chunked into ~180-word pieces with 30-word overlap, tagged with source file, doc type, page number |
| **2. Embed** | Each chunk → vector via `all-MiniLM-L6-v2` → upserted into ChromaDB (idempotent on `chunk_id`) |
| **3. Extract entities** | Same chunks → local LLM with constrained JSON-extraction prompt → entities + relationships → upserted into Neo4j, linked to source chunk |
| **4. Ask** | Question embedded → matched against vector index → if similarity clears threshold, retrieved excerpts + strict "answer only from this context" prompt → LLM answer + citations |
| **5. Predict** | Sensor readings → trained Random Forest → predicted RUL → shown on Dashboard, drives RCA alert priority |
| **6. Investigate** | Alert fires → RCA assistant: telemetry review → hypothesis selection → remediation + compliance doc, fully logged |

---

## 🛠️ Tech Stack

| Layer | Technology | Why |
|---|---|---|
| **Frontend** | Single-file HTML + Tailwind CSS + vanilla JS | Zero build step, 4 client-side-routed views |
| **Backend API** | Python · FastAPI | Async, auto-generated `/docs`, clean Pydantic validation |
| **LLM (generation)** | [Ollama](https://ollama.com/) — `qwen2.5:7b` | 100% local, no API cost, no data leaves the machine |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) | Local, free, ~80 MB, fast enough for interactive search |
| **Vector store** | [ChromaDB](https://www.trychroma.com/) (persistent, cosine similarity) | Simple, embeddable, no external service required |
| **Knowledge graph** | [Neo4j](https://neo4j.com/) Community Edition | Native graph queries for entity relationships |
| **ML — predictive maintenance** | `scikit-learn` Random Forest | Strong baseline, interpretable feature importances |
| **Document parsing** | `pdfplumber` (PDF), Python `csv` (CSV) | Page-aware extraction, auto free-text column detection |

---

## 📁 Repository Structure

```
AI-for-Industrial-Knowledge-Intelligence/
├── backend/
│   ├── app/
│   │   ├── main.py                  # registers all FastAPI routers
│   │   ├── core/
│   │   │   └── config.py            # settings, .env driven
│   │   ├── models/                  # Pydantic request/response schemas
│   │   │   ├── rul_schemas.py
│   │   │   ├── ingestion_schemas.py
│   │   │   ├── embedding_schemas.py
│   │   │   ├── copilot_schemas.py
│   │   │   └── knowledge_graph_schemas.py
│   │   ├── services/                # business logic per feature
│   │   │   ├── rul_service.py
│   │   │   ├── ingestion_service.py
│   │   │   ├── embedding_service.py
│   │   │   ├── copilot_service.py
│   │   │   ├── entity_extraction_service.py
│   │   │   └── knowledge_graph_service.py
│   │   └── routers/                 # HTTP endpoints
│   │       ├── rul.py
│   │       ├── ingestion.py
│   │       ├── embedding.py
│   │       ├── copilot.py
│   │       └── knowledge_graph.py
│   ├── storage/
│   │   ├── uploads/                 # uploaded source files
│   │   └── vector_store/            # ChromaDB persistent store
│   ├── requirements.txt
│   └── .env                         # OLLAMA_BASE_URL, OLLAMA_MODEL, NEO4J_*
├── data/
│   ├── raw/                         # see Datasets section
│   │   ├── cmapss/
│   │   ├── osha_severe_injury/
│   │   ├── pidqa/
│   │   ├── pid_symbols/
│   │   ├── naval_propulsion/
│   │   └── mimmi/                   # ⚠️ folder is spelled "mimmi" (typo, extra "m")
│   └── processed/
│       ├── cmapss_fd001_train_labeled.csv
│       └── ingested_chunks/<doc_type>/*.json
├── frontend/
│   └── index.html                   # single-file dashboard, 4 views
├── models/
│   └── cmapss_fd001_rf_baseline.pkl
├── notebooks/
│   ├── cmapss_fd001_eda.py
│   └── cmapss_fd001_rf_baseline.py
├── docs/
└── tests/
```

---

## 🔌 API Reference

<details>
<summary><strong>RUL Prediction</strong> — <code>/api/rul</code></summary>

| Endpoint | Method | Purpose |
|---|:---:|---|
| `/api/rul/predict` | `POST` | Predict RUL for one engine/asset from sensor readings |
| `/api/rul/predict/batch` | `POST` | Predict RUL for many assets in one call |
| `/api/rul/model-info` | `GET` | Metadata + test-set metrics for the loaded model |

```bash
curl -X POST http://localhost:8000/api/rul/predict \
  -H "Content-Type: application/json" \
  -d '{"engine_id": "P-7002", "readings": {"op_setting_1": 0.0023, "sensor_1": 518.67, "...": "..."}}'
```
</details>

<details>
<summary><strong>Document Ingestion</strong> — <code>/api/ingestion</code></summary>

| Endpoint | Method | Purpose |
|---|:---:|---|
| `/api/ingestion/upload` | `POST` | Upload + chunk one PDF or CSV |
| `/api/ingestion/ingest-directory` | `POST` | Batch-ingest every matching file in a server-side folder |
| `/api/ingestion/status` | `GET` | Summary of everything ingested so far |
</details>

<details>
<summary><strong>Embedding / Semantic Search</strong> — <code>/api/embedding</code></summary>

| Endpoint | Method | Purpose |
|---|:---:|---|
| `/api/embedding/build` | `POST` | Embed every ingested chunk into ChromaDB |
| `/api/embedding/search` | `POST` | Raw semantic search over the vector store |
| `/api/embedding/stats` | `GET` | Vector count in the store |
</details>

<details>
<summary><strong>Expert Copilot</strong> — <code>/api/copilot</code></summary>

| Endpoint | Method | Purpose |
|---|:---:|---|
| `/api/copilot/ask` | `POST` | Ask the RAG-grounded Expert Copilot a question |

```bash
curl -X POST http://localhost:8000/api/copilot/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the last maintenance check on V402?", "top_k": 4}'
```
</details>

<details>
<summary><strong>Knowledge Graph</strong> — <code>/api/knowledge-graph</code></summary>

| Endpoint | Method | Purpose |
|---|:---:|---|
| `/api/knowledge-graph/build` | `POST` | Extract entities/relationships from ingested chunks into Neo4j |
| `/api/knowledge-graph/search` | `POST` | Search graph entities by name / type |
| `/api/knowledge-graph/entity/{name}` | `GET` | Full relationship + source detail for one entity |
| `/api/knowledge-graph/stats` | `GET` | Graph size summary |
</details>

Interactive Swagger docs are auto-generated by FastAPI at **`http://localhost:8000/docs`**.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) installed, with a model pulled: `ollama pull qwen2.5:7b`
- [Neo4j](https://neo4j.com/download/) running locally (only needed for the Knowledge Graph module)
- No Node.js required — the frontend is a single static HTML file

### 1. Clone & set up the backend

```bash
git clone <your-repo-url>
cd AI-for-Industrial-Knowledge-Intelligence/backend

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env            # then edit OLLAMA_BASE_URL / OLLAMA_MODEL / NEO4J_*
```

### 2. Train the RUL model (first run only)

```bash
python notebooks/cmapss_fd001_eda.py
python notebooks/cmapss_fd001_rf_baseline.py
# → produces models/cmapss_fd001_rf_baseline.pkl
```

### 3. Start the backend

```bash
uvicorn app.main:app --reload
# → http://localhost:8000
```

### 4. Ingest & index documents

```bash
# Upload a document
curl -X POST http://localhost:8000/api/ingestion/upload \
  -F "file=@your_document.pdf" -F "doc_type=sop"

# Build the vector index
curl -X POST http://localhost:8000/api/embedding/build

# Build the knowledge graph (requires Neo4j running)
curl -X POST http://localhost:8000/api/knowledge-graph/build
```

### 5. Open the frontend

Just open `frontend/index.html` in a browser — it talks to the backend at `http://localhost:8000` by default. No build step, no bundler.

> **Windows / PowerShell users:** use `Invoke-RestMethod` instead of `curl` — PowerShell's `curl` is aliased to `Invoke-WebRequest` and doesn't handle `-X`/`-d` flags the same way.

---

## 📚 Datasets

All datasets are free/open, chosen so the entire pipeline can be demoed and evaluated without proprietary plant data.

### ✅ Currently ingested & actively used

| Dataset | Size | Used For | Link |
|---|---|---|---|
| **NASA C-MAPSS FD001** | ~5 MB | Trains + evaluates the RUL prediction model | [phm-datasets.s3.amazonaws.com](https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip) |
| **OSHA Severe Injury Reports** | Small–medium | 105,342 real incident chunks — powers the Copilot's safety knowledge base | [osha.gov/severeinjury](https://www.osha.gov/severeinjury) |

### 🟡 Collected — ready for next build phase

| Dataset | Size | Intended Use | Link |
|---|---|---|---|
| **PIDQA** | Small (JSON/text) | 48k real Q&A pairs w/ ground-truth Cypher — Asset Explorer graph Q&A eval | [github.com/mgupta70/PIDQA](https://github.com/mgupta70/PIDQA) |
| **Dataset-P&ID** (Hugging Face) | ~1–2 GB | Real P&ID images + YOLO labels — digitising real drawings | [huggingface.co/datasets/hamzas/digitize-pid-yolo](https://huggingface.co/datasets/hamzas/digitize-pid-yolo) |
| **Kaggle Predictive Maintenance** | ~1 MB | 10k-row failure classification cross-check | [kaggle.com/.../machine-predictive-maintenance-classification](https://www.kaggle.com/datasets/shivamb/machine-predictive-maintenance-classification) |
| **UCI Naval Propulsion Plants** | ~5 MB | Second clean RUL/decay dataset | [archive.ics.uci.edu/dataset/316](https://archive.ics.uci.edu/dataset/316/condition+based+maintenance+of+naval+propulsion+plants) |
| **MIMII (6 dB pump only)** | ~7.7 GB | Acoustic/vibration anomaly detection demo | [zenodo.org/records/3384388](https://zenodo.org/records/3384388) |

> **Note:** PIDQA and the Dataset-P&ID images are graph-QA benchmark / symbol-detection training data, **not** prose text — they are not routed through the document-ingestion pipeline.

---

## 📊 Model Performance

**Random Forest — NASA C-MAPSS FD001, official test split**

| Metric | Value |
|---|---|
| MAE | **12.15 cycles** |
| RMSE | **17.19 cycles** |
| NASA Scoring Function | **877.5** *(lower is better — official FD001 baselines typically score ~500–1500)* |
| Top features | `sensor_11`, `sensor_9`, `sensor_4` |

The NASA scoring function is **asymmetric by design** — it penalises *late* predictions (predicting more RUL than actually remains, i.e. failing to warn in time) far more heavily than early/conservative ones, matching real operational risk.

---

## ✅ Build Status

| Module | Status | Detail |
|---|:---:|---|
| RUL Prediction API | 🟢 Tested & working | Trained, evaluated on official FD001 split, served live over REST |
| Document Ingestion | 🟢 Tested & working | Tested end-to-end on the full 105k-row OSHA dataset |
| Embedding / Vector Search | 🟢 Tested & working | All 105,342 OSHA chunks embedded & searchable |
| Expert Copilot (RAG) | 🟢 Tested & working | Confirmed live in-browser with real grounded, cited answers |
| Knowledge Graph backend | 🟢 Built | Entity extraction + Neo4j pipeline implemented |
| Asset Explorer frontend | 🟡 Partially wired | UI complete; some demo nodes still hardcoded pending full graph hookup |
| Maintenance RCA backend | 🟡 Frontend complete, backend pending | Hypothesis %/compliance doc currently scripted; real backend is next |
| Compliance / Lessons-Learned agent | 🔴 Not started | Data foundation (OSHA + ingestion pipeline) already in place |

---

## 🐛 Known Gotchas & Troubleshooting

<details>
<summary><strong>Click to expand</strong></summary>

1. **`.env` overrides `config.py` defaults.** pydantic-settings loads `.env` with priority over Python class defaults — always check `.env`, not just `config.py`, for runtime config changes. `.env` edits need a manual `uvicorn` restart (`--reload` only watches `.py` files).
2. **ChromaDB has a max batch size** (~5461 observed). A single `upsert()` above that throws `chromadb.errors.InternalError`. Fixed by batching in groups of 500.
3. **Windows + `requests` + localhost can hit proxy issues.** `requests` respects `HTTP_PROXY`/`HTTPS_PROXY` env vars, which can route even `localhost` traffic through a proxy. Fixed by passing `proxies={"http": "", "https": ""}` explicitly.
4. **PowerShell's `curl` ≠ real curl.** It's aliased to `Invoke-WebRequest`. Use `Invoke-RestMethod` with `-Method`/`-Body`/`-ContentType` instead.
5. **`ollama serve` "address already in use"** just means Ollama is already running as a background service — safe to ignore.
6. **MIMII folder is `mimmi`** (typo, extra "m") in some setups — check your actual folder name.
7. **PIDQA CSVs and the P&ID image dataset are not prose text** — don't route them through the document-ingestion pipeline; they're graph-QA/symbol-detection training data for a future Asset Explorer upgrade.

</details>

---

## 🗺️ Roadmap

- [ ] Wire the Asset Explorer frontend fully to the Neo4j backend (remove remaining hardcoded demo nodes)
- [ ] Build the real Maintenance RCA backend (replace scripted hypothesis-matching % and compliance-doc generation)
- [ ] Quality & Regulatory Compliance agent — map regulations against procedures/inspection records using the existing ingestion pipeline
- [ ] Lessons Learned / Failure Intelligence engine on top of the ingested OSHA corpus
- [ ] Extend Asset Explorer with PIDQA graph-QA evaluation
- [ ] P&ID image digitisation via the Hugging Face Dataset-P&ID (YOLO) set
- [ ] Acoustic anomaly detection demo using MIMII

---

## 🌟 Impact

Every feature in IndusIntel maps directly back to a cost named in the problem statement:

- The **Copilot** cuts into the 35% of working hours lost to searching for information
- The **unified Dashboard** replaces the 7–12 disconnected systems a typical plant runs across
- The **RUL model + RCA assistant** attack the 18–22% of unplanned downtime tied to fragmented failure context
- The **Knowledge Graph** — by turning every document an experienced engineer has ever written into a queryable, connected asset — is a direct answer to the coming knowledge cliff, capturing operational knowledge before it retires with the people who hold it

---

## License

This project was built for a hackathon submission. Add your preferred license here (e.g. MIT) before publishing publicly.

<div align="center">

**Built for the "AI for Industrial Knowledge Intelligence" Hackathon**
Theme: Industrial Intelligence · Document Management · Knowledge Engineering · Quality

</div>
