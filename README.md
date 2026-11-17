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

Modular, read-only intelligence layer. MVP use case: **GitHub** — sync into Neo4j Aura + Pinecone, answer with Groq, grounded by citations.

## Stack

- FastAPI + static UI (local) / Gradio on **Hugging Face Spaces** (public demo)
- Neo4j Aura (knowledge graph — cloud)
- Pinecone (vector evidence — cloud)
- fastembed ONNX embeddings (384-d MiniLM)
- Groq for chat completions
- GitHub Personal Access Token (read-only sync)

## Layout

```text
Dockerfile.render / render.yaml   optional Render deploy (API + UI)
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

## Deploy on Hugging Face Spaces (Gradio + Pinecone)

Public demo Space uses **Neo4j Aura + Pinecone** (no Chroma on the Space).

### Space secrets

| Secret | Notes |
|--------|--------|
| `VECTOR_BACKEND` | `pinecone` |
| `EMBEDDING_BACKEND` | `fastembed` |
| `PINECONE_API_KEY` | Pinecone console |
| `PINECONE_INDEX` | e.g. `intelligence-layer` |
| `PINECONE_CLOUD` / `PINECONE_REGION` | e.g. `aws` / `us-east-1` |
| `PINECONE_DIMENSION` | `384` |
| `NEO4J_URI` | `neo4j+s://….databases.neo4j.io` |
| `NEO4J_USER` / `NEO4J_PASSWORD` / `NEO4J_DATABASE` | Aura |
| `GITHUB_TOKEN` / `GITHUB_ORG` / `GITHUB_ACCOUNT_TYPE` | sync |
| `GROQ_API_KEY` / `GROQ_MODEL` | optional if UI pastes key |
| `TENANT_ID` / `SYNC_SINCE_DAYS` | e.g. `default` / `800` |

After deploy: open the Space → **Sync** once → ask.

```bash
git push space main:main
```

## Deploy on Render free (API + UI)

Data stays in the cloud: **Neo4j Aura** + **Pinecone**. Render only runs FastAPI + the static UI.

**Free tier (512MB):** the Docker image uses **fastembed** (ONNX), not PyTorch — torch will OOM on free.

### 1. Push this repo to GitHub/GitLab

Commit `Dockerfile.render`, `requirements-render.txt`, `render.yaml` (never commit `.env`). Root must not contain `Dockerfile` or HF Gradio Spaces will build Docker and miss `space_app.py`.

### 2. Create the Web Service

**Option A — Blueprint:** Render → **New** → **Blueprint** → this repo ([`render.yaml`](render.yaml), `plan: free`).

**Option B — Manual:** **New** → **Web Service** → Docker → **Free** plan.

### 3. Environment variables

| Key | Notes |
|-----|--------|
| `VECTOR_BACKEND` | `pinecone` |
| `EMBEDDING_BACKEND` | `fastembed` |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` (384-d, same as Pinecone index) |
| `PINECONE_API_KEY` / `PINECONE_INDEX` | Pinecone console |
| `PINECONE_CLOUD` / `PINECONE_REGION` | e.g. `aws` / `us-east-1` |
| `PINECONE_DIMENSION` | `384` |
| `NEO4J_URI` | `neo4j+s://….databases.neo4j.io` (**`+s` on Render**, not `+ssc`) |
| `NEO4J_USER` / `NEO4J_PASSWORD` / `NEO4J_DATABASE` | Aura |
| `GITHUB_TOKEN` / `GITHUB_ORG` / `GITHUB_ACCOUNT_TYPE` | sync |
| `GROQ_API_KEY` / `GROQ_MODEL` | optional if UI sends key |
| `TENANT_ID` | `default` |
| `SYNC_SINCE_DAYS` | e.g. `800` |

Health check: `/health`. URL: `https://<service>.onrender.com/`.

Free services **sleep** when idle — first request after sleep can take ~1 minute.

### 4. After first deploy

1. Open the Render URL  
2. Sync once (`POST /v1/sync`) so Aura + Pinecone are filled  
3. Ask in the UI  

First boot downloads the ONNX embedding model into `/tmp`.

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
