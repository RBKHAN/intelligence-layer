---
title: Intelligence Layer
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "5.9.1"
app_file: space_app.py
pinned: false
---

# Intelligence Layer (GitHub MVP)

Modular, read-only intelligence layer. MVP use case: **GitHub** — sync org context into Neo4j + Chroma, answer questions with Groq, grounded by citations.

## Stack

- FastAPI + static UI (deployed on **Render**)
- Neo4j Aura (knowledge graph — cloud)
- Pinecone (vector evidence — cloud)
- Chroma optional for local-only fallback
- sentence-transformers (`all-MiniLM-L6-v2`) for embeddings
- Groq for chat completions
- GitHub Personal Access Token (read-only sync)

## Layout

```text
Dockerfile / render.yaml   Render deploy (API + UI)
app/                       FastAPI routes + DI + static UI
core/                      ports, stores, clients, services, ontology registry
packs/github/              github.v1 ontology, connector, mapper, recipes, prompts
tests/unit/                fakes-based unit tests
```

Ontology is **registry-based** (not runtime). Adding another use case later means a new pack under `packs/` plus registry YAML — core sync/ask stay the same.

## Quick start (local)

```bash
cp .env.example .env
# fill GITHUB_TOKEN, GROQ_API_KEY, Neo4j Aura creds
# personal: GITHUB_ACCOUNT_TYPE=user and GITHUB_ORG=your-username (or leave blank to auto-detect)

docker compose up -d
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8080
```

Open the UI at [http://localhost:8080/](http://localhost:8080/) — question, streaming answer, and Native vs Optimized token totals.

## Deploy on Render (API + UI)

Data stays in the cloud: **Neo4j Aura** + **Pinecone**. Render only runs FastAPI + the static UI.

### 1. Push this repo to GitHub/GitLab

Render builds from a git remote. Commit `Dockerfile`, `render.yaml`, and app code (never commit `.env`).

### 2. Create the Web Service

**Option A — Blueprint:** Render Dashboard → **New** → **Blueprint** → select this repo (uses [`render.yaml`](render.yaml)).

**Option B — Manual:** **New** → **Web Service** → connect repo → **Docker** runtime → instance **Starter** (recommended; free 512MB often OOMs with sentence-transformers).

### 3. Environment variables

Set these in Render → Environment (mark secrets as secret):

| Key | Notes |
|-----|--------|
| `VECTOR_BACKEND` | `pinecone` |
| `PINECONE_API_KEY` | from Pinecone console |
| `PINECONE_INDEX` | e.g. `intelligence-layer` |
| `PINECONE_CLOUD` / `PINECONE_REGION` | e.g. `aws` / `us-east-1` |
| `PINECONE_DIMENSION` | `384` |
| `NEO4J_URI` | `neo4j+s://….databases.neo4j.io` (**`+s` on Linux/Render**, not `+ssc`) |
| `NEO4J_USER` / `NEO4J_PASSWORD` / `NEO4J_DATABASE` | Aura creds |
| `GITHUB_TOKEN` / `GITHUB_ORG` / `GITHUB_ACCOUNT_TYPE` | sync |
| `GROQ_API_KEY` / `GROQ_MODEL` | optional if UI sends key |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` |
| `TENANT_ID` | `default` |
| `SYNC_SINCE_DAYS` | e.g. `800` |
| `TORCH_DEVICE` | `cpu` |

Health check path: `/health`. Public UI: `https://<service>.onrender.com/`.

### 4. After first deploy

1. Open the Render URL  
2. `POST /v1/sync` (or add a sync control in the UI later) so Aura + Pinecone are filled  
3. Ask questions in the UI  

First build downloads the embedding model — several minutes.

## API (local FastAPI)

- `GET /health`
- `GET /v1/ontologies/github`
- `POST /v1/sync` — body optional `{ "repos": ["org/repo"], "since_days": 90 }`
- `POST /v1/ask` — `{ "use_case": "github", "query": "...", "groq_api_key": "gsk_..." }`  
  (or header `X-Groq-Api-Key`; falls back to server `GROQ_API_KEY`)

Example ask with your own Groq key:

```bash
curl -s http://localhost:8080/v1/ask -H "Content-Type: application/json" ^
  -H "X-Groq-Api-Key: gsk_your_key" ^
  -d "{\"use_case\":\"github\",\"query\":\"Which workflows failed recently?\"}"
```

## Tests

```bash
pytest tests/unit -q
```

## Token usage / optimization demo

Every `/v1/ask` response includes a `tokens` object. The UI shows **Optimized context** vs **Native context** and tokens saved.

`optimization` compares **production caps** (4 chunks, compact props, path limits) against dumping the **same retrieved set** without those caps — so you can show graph+hybrid retrieve is not “send the whole repo.”

## Notes

- Single-tenant via `TENANT_ID`; every Neo4j node/edge and Chroma metadata includes `tenant_id`.
- Sync is idempotent (`MERGE` / stable chunk ids).
- No GitHub write operations in this MVP.
- Vectors: set `VECTOR_BACKEND=pinecone` with `PINECONE_API_KEY` + `PINECONE_INDEX` for cloud (recommended with Aura). Local fallback: `VECTOR_BACKEND=chroma` + `docker compose` Chroma.
