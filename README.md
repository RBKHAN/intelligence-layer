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
packs/documents/           dynamic documents loader, LLM graph extractor, sync, recipes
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
- `GET /v1/cache/stats`
- `POST /v1/sync` — body optional `{ "repos": ["org/repo"], "since_days": 90 }`
- `POST /v1/sync/documents` — `{ "folder_path": "data/sample_pdfs", "extract_graph": true, "max_docs": null }`
- `POST /v1/feedback` — `{ "query": "...", "answer": "...", "rating": "up" | "down", "correction": "..." }`
- `GET /v1/feedback/stats` — `?tenant_id=default&limit=10`
- `POST /v1/ask` — `{ "use_case": "auto" | "github" | "documents", "query": "...", "groq_api_key": "gsk_..." }`  
  (defaults to `"github"` on the API and `"auto"` in the Web UI; also accepts header `X-Groq-Api-Key`, falling back to server `GROQ_API_KEY`)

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

## Token Optimization & Security Layer (Step 1-Changes)

Added a dedicated optimization, ingestion, and guardrail layer under `core/` to reduce LLM token waste and harden `/v1/ask`:

- **Real BPE Token Counter (`core/tokens.py`):** Replaced the `len // 4` heuristic with `tiktoken` (`cl100k_base`, with offline fallback) and a per-section `TokenBudget` allocator so context limits and token-savings numbers are accurate on code, JSON, and file paths.
- **Structure-Aware Recursive Chunking (`core/ingestion/chunker.py`, `packs/github/mapper.py`):** Replaced zero-overlap fixed-character slicing with Markdown-header + recursive boundary splitting (15% overlap, `[File | Section]` metadata prefix) and removed lockfiles (`package-lock.json`, `pnpm-lock.yaml`, `yarn.lock`) from `IMPORTANT_FILES` to keep noisy dependency hashes out of the vector store.
- **Two-Tier L1 + L2 Semantic Cache (`core/optimization/cache.py`, `app/deps.py`, `ask_service.py`, `sync_service.py`):** Checks normalized exact-hash matches (L1) and `FastEmbed` cosine-similarity matches ≥ 0.92 (L2) before hitting Neo4j, Pinecone, or Groq — serving repeated or paraphrased queries at 0 LLM tokens, with 30-minute TTL and automatic tenant invalidation on `POST /v1/sync`. Live stats are exposed at `GET /v1/cache/stats`.
- **Prompt-Injection & PII Guardrail (`core/security.py`, `ask_service.py`):** Blocks prompt-injection and delimiter attacks before retrieval (0 DB / 0 LLM tokens) and redacts PII and API keys on both input and output.
- **Deduplicated Prompt Packer (`core/optimization/prompt_packer.py`):** Added canonical entity deduplication and similarity-threshold chunk pruning (ready for Step 2 prompt integration).
- **Lazy Chroma Import (`app/deps.py`):** Moved `ChromaVectorStore` import inside the `chroma` branch so cloud deployments using Pinecone + `requirements-render.txt` do not require `chromadb`.
- **Deduplicated Prompt Packer & Similarity Pruning (`core/optimization/prompt_packer.py`, `packs/github/prompts.py`, `core/stores/`):** Preserved cosine similarity scores from Pinecone and Chroma on `EvidenceChunk`, replaced the old multi-section prompt builder with canonical entity deduplication, and pruned low-relevance chunks (`score < 0.35`) within hard `tiktoken` section budgets.

## Multidirectional Agentic Layer & Memory (Step 2)

Both `POST /v1/ask` and `POST /v1/ask/stream` (used by the web UI) now run through a token-aware, multidirectional agent (`core/agent/graph.py`) backed by zero-token routing, bidirectional Graph ↔ Vector retrieval, and SQLite memory.

### Architecture Overview

- **Zero-Token Query Router (`core/optimization/router.py`)**: Classifies every query before retrieval or LLM execution and selects the lowest-cost Groq model tier:
  - `chitchat` → skips retrieval and LLM (`0` tokens)
  - `graph_only` → Neo4j structural lookup only + `openai/gpt-oss-20b` (skips FastEmbed & vector search; supports singular/plural repo queries)
  - `hybrid_rag` → bidirectional Neo4j ↔ Vector retrieval + `openai/gpt-oss-20b` (factual) or `openai/gpt-oss-120b` (analytical / `>16` words)
  - `agent_task` → executes live actions (e.g., `trigger_repo_sync`) directly at `0` LLM tokens
- **Bidirectional Retrieval & Bounded Self-Correction (`core/agent/tools.py`, `core/agent/graph.py`)**:
  - Supports both **Graph → Vector** (forward entity scoping) and **Vector → Graph** reverse expansion when entity linking misses.
  - Grades packed context with `PromptPacker` (`score >= 0.35`); if context is weak, performs at most **1 deterministic query rewrite** using memory hints (`0` extra LLM tokens) before returning a grounded fallback.
  - Runs deterministically in pure Python by default and can compile to a native LangGraph `StateGraph` (`build_langgraph`) when `langgraph` is installed.
- **Token-Bounded Persistent Memory (`core/memory/`)**:
  - **Short-Term (`short_term.py`)**: Per-session SQLite history (`./data/short_term_memory.db`) capped at **600 tokens**, summarizing older turns and pruning bulky previous tool payloads.
  - **Long-Term (`long_term.py`)**: Cross-session SQLite memory (`./data/long_term_memory.db`) isolated by `(tenant_id, user_id)` with selective top-2 FastEmbed cosine recall (`>= 0.72`, capped at **150 tokens**).
- **Web UI, Guardrails & Reliability Hardening (`app/static/app.js`, `app/routes/ask.py`, `core/security.py`, `core/clients/groq_llm.py`, `core/services/ask_service.py`)**:
  - Web UI makes the browser Groq API key optional (automatically falling back to server `.env` `GROQ_API_KEY`), persists `session_id` per browser tab for SQLite memory, and displays `route_mode` and `model_used` alongside token savings.
  - Tier-1 input guardrails block prompt injection as well as credential/`.env`/API-key exfiltration queries at **0 DB / 0 LLM tokens**, with expanded output secret redaction (`gsk_`, `sk-`, `ghp_`, `pcsk_`, `AIza`).
  - `GroqLLMClient` uses `max_tokens=1024`, enforces a plain-Markdown no-tool directive, and includes a 1x retry guard against `tool_use_failed` responses.
  - Confidence scoring credits verified Neo4j graph hits on `graph_only` routes instead of requiring Pinecone citations.

### Example Request (`POST /v1/ask` or `POST /v1/ask/stream`)

```json
{
  "use_case": "github",
  "query": "Explain the tech stack and recent commits in fastapi/full-stack-fastapi-template",
  "session_id": "sess-001",
  "user_id": "dev-alice"
}
```

## Dynamic Documents Pack & Multi-Pack Routing (Step 3A)

Intelligence Layer now supports arbitrary local document folders alongside GitHub repositories without adding heavy RAG frameworks (`pypdf` + `python-docx` + `fastembed` only, keeping memory within Render's 512MB free tier).

### Module Layout (`packs/documents/`)

- **`loader.py`**: Recursively scans a folder for `.pdf` (page-by-page via `pypdf`), `.docx` (paragraphs and tables via `python-docx`), `.txt`, `.md`, and `.csv`. Safely skips hidden files/directories, empty files, unsupported extensions, and unreadable files with warnings. Reuses `core/ingestion/chunker.py` with `[File: <rel_path> | Page: <n>]` (or `[File: <rel_path>]`) headers and deterministic chunk IDs.
- **`extractor.py`**: Uses `LLMClient.complete(...)` with strict JSON-only output capped at `<= 1500` tokens (`estimate_tokens`) to extract deduplicated entities and relations, stripping accidental markdown fences and falling back cleanly to an empty result on parse or API errors.
- **`sync.py`**: `DocumentSyncService` idempotently upserts nodes, edges, and document vector chunks via the existing `GraphStore`, `VectorStore`, and `Embedder` ports, then invalidates the tenant's `SemanticCache`.
- **`recipes.py`**: Zero-LLM `link_document_entities(...)` matches explicit filenames, quoted/capitalized phrases, filtered tokens, and broad listing queries against `:Document` and `:Entity` nodes.

### Schema-Free Neo4j Graph Model

LLM-generated strings are never interpolated into Cypher labels or relationship types. Every document node and edge carries `tenant_id` and `source_pack="documents"`:

- **`:Document`** (`entity_id="doc:<posix_rel_path>"`, `path`, `title`, `extension`, `page_count`)
- **`:Entity`** (`entity_id="ent:<slug>"`, `name`, `slug`, `category` storing the inferred entity type, `summary`)
- **`:MENTIONS`** (`:Document -> :Entity`)
- **`:RELATES_TO`** (`:Entity -> :Entity`, with `relation` stored as a relationship property)

### Multi-Pack `use_case` Routing

`POST /v1/ask` and `POST /v1/ask/stream` accept `use_case` in `{"auto", "github", "documents"}` (default `"github"` on the API for backwards compatibility; `"auto"` in the Web UI Scope selector):

- **`github`**: Uses the GitHub ontology and `packs/github/recipes.py`.
- **`documents`**: Uses `link_document_entities`, scopes vector retrieval to document chunks, and applies a document-grounded prompt instructing inline `[File | Page/Section]` citations.
- **`auto`**: Zero-LLM deterministic routing (`select_pack`) scores document vs. GitHub signals and routes to `"documents"` when document signals exceed GitHub signals (defaulting to `"github"` when ambiguous).

### PowerShell Examples

Sync a local documents folder:

```powershell
$body = @{
    folder_path   = "data/sample_pdfs"
    extract_graph = $true
} | ConvertTo-Json

Invoke-RestMethod -Method Post `
    -Uri "http://localhost:8080/v1/sync/documents" `
    -ContentType "application/json" `
    -Body $body
```

Ask a question against synced documents (or with `use_case = "auto"`):

```powershell
$askBody = @{
    use_case = "documents"
    query    = "Summarize the key obligations in contract.pdf"
} | ConvertTo-Json

Invoke-RestMethod -Method Post `
    -Uri "http://localhost:8080/v1/ask" `
    -ContentType "application/json" `
    -Body $askBody
```

## Feedback Loop & Self-Correction (Step 3B)

Users can rate answers with 👍 / 👎 and optionally submit a factual correction so stale cached replies are evicted and verified corrections are recalled on future queries:

- **SQLite Feedback Store (`core/memory/feedback_store.py`)**: Persists tenant- and user-scoped feedback events in `data/feedback.db` (configurable via `FEEDBACK_DB_PATH`).
- **Feedback API (`app/routes/feedback.py`)**:
  - `POST /v1/feedback`:
    - `rating: "up"` records approval without invalidating cache or writing to memory.
    - `rating: "down"` invalidates the tenant's L1/L2 `SemanticCache` (`invalidate_tenant`) so stale answers are not re-served.
    - Optional `correction` text is validated and PII-redacted through `SecurityGuardrail` (prompt injection or credential-exfiltration attempts return HTTP `400` without touching memory or the feedback store); valid corrections on `rating: "down"` are stored in `LongTermMemoryStore` under `category="user_correction"` scoped to `(tenant_id, user_id)`.
  - `GET /v1/feedback/stats`: Returns tenant-scoped totals (`total`, `thumbs_up`, `thumbs_down`, `corrections_count`, `approval_rate`) and recent feedback items.
- **Web UI Controls (`app/static/`)**: After an answer completes, a compact feedback bar appears beneath the Answer card with **👍 Helpful** and **👎 Needs fix** buttons; clicking **👎 Needs fix** reveals an optional correction input and **Submit** button, displaying live confirmation (`Cache cleared` / `Correction saved to memory`) or server guardrail error details.

### PowerShell Examples

Submit negative feedback with a correction:

```powershell
$fbBody = @{
    tenant_id  = "default"
    user_id    = "default"
    query      = "What is the SLA in policy.pdf?"
    answer     = "SLA is 99%."
    rating     = "down"
    correction = "SLA is 99.95% uptime per page 3."
    use_case   = "documents"
    route      = "hybrid_rag"
} | ConvertTo-Json

Invoke-RestMethod -Method Post `
    -Uri "http://localhost:8080/v1/feedback" `
    -ContentType "application/json" `
    -Body $fbBody
```

Check tenant feedback stats:

```powershell
Invoke-RestMethod -Method Get `
    -Uri "http://localhost:8080/v1/feedback/stats?tenant_id=default&limit=10"
```


