---
title: Intelligence Layer
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "4.44.1"
app_file: space_app.py
pinned: false
---

# Intelligence Layer (GitHub MVP)

Modular, read-only intelligence layer. MVP use case: **GitHub** — sync org context into Neo4j + Chroma, answer questions with Groq, grounded by citations.

## Stack

- FastAPI (local) / Gradio (Hugging Face Space demo)
- Neo4j (knowledge graph — Aura for cloud)
- Chroma (vector evidence — HTTP locally, persistent disk on Spaces)
- sentence-transformers (`all-MiniLM-L6-v2`) for embeddings
- Groq for chat completions
- GitHub Personal Access Token (read-only sync)
- Personal accounts supported via `GITHUB_ACCOUNT_TYPE=user`

## Layout

```text
space_app.py         Gradio entrypoint for Hugging Face Spaces
app/                 FastAPI routes + DI + static UI
core/                ports, stores, clients, services, ontology registry
packs/github/        github.v1 ontology, connector, mapper, recipes, prompts
tests/unit/          fakes-based unit tests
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

## Deploy (free public demo — Hugging Face Gradio Space)

Docker Spaces are paid; use a **Gradio** Space instead.

### 1. Create the Space

1. Sign in at [huggingface.co](https://huggingface.co)
2. **New Space** → name it (e.g. `intelligence-layer`)
3. SDK: **Gradio** (not Docker)
4. Visibility: **Public**
5. Hardware: free CPU is fine

### 2. Add Space secrets

Space → **Settings** → **Variables and secrets** → add as **secrets**:

| Secret | Example / notes |
|--------|-----------------|
| `GITHUB_TOKEN` | classic PAT with repo read |
| `GITHUB_ORG` | your GitHub username (personal) |
| `GITHUB_ACCOUNT_TYPE` | `user` |
| `NEO4J_URI` | `neo4j+s://YOUR_ID.databases.neo4j.io` (use `+s` on Linux/Spaces) |
| `NEO4J_USER` | Aura username (often instance id) |
| `NEO4J_PASSWORD` | Aura password |
| `NEO4J_DATABASE` | Aura database name |
| `GROQ_API_KEY` | optional; UI can still paste a key |
| `GROQ_MODEL` | e.g. `llama-3.3-70b-versatile` |
| `CHROMA_MODE` | `persistent` |
| `CHROMA_PATH` | `./data/chroma` |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` |
| `TENANT_ID` | `default` |
| `SYNC_SINCE_DAYS` | `800` |

Rotate any keys that were ever pasted into chat or committed.

### 3. Push this repo to the Space

```bash
# from the project root (after committing your changes)
git remote add space https://huggingface.co/spaces/<YOUR_HF_USERNAME>/<SPACE_NAME>
git push space main
```

If the Space default branch is `master`, push to that instead. You may need a [HF access token](https://huggingface.co/settings/tokens) with write access as the git password.

First build downloads `sentence-transformers` weights — can take several minutes.

### 4. Use the demo

1. Open `https://huggingface.co/spaces/<YOUR_HF_USERNAME>/<SPACE_NAME>`
2. Wait until the Space is **Running**
3. Click **Sync GitHub → graph + vectors** once (fills Aura + local Chroma)
4. Ask a GitHub question; compare Optimized vs Native context tokens

Cold starts: free Spaces sleep when idle. After wake, click **Sync** again if Chroma disk was empty.

### Optional: try Gradio locally

```bash
# with CHROMA_MODE=persistent in .env (or leave defaults set by space_app)
python space_app.py
```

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
- Local: `CHROMA_MODE=http` + `docker compose` Chroma. Spaces: `CHROMA_MODE=persistent`.
