from pydantic import BaseModel, Field


class SyncRequest(BaseModel):
    repos: list[str] | None = None
    since_days: int | None = None


class DocumentSyncRequest(BaseModel):
    folder_path: str = Field(min_length=1)
    extract_graph: bool = True
    max_docs: int | None = Field(default=None, ge=1)


class SyncResult(BaseModel):
    tenant_id: str
    repos_synced: int
    nodes_upserted: int
    edges_upserted: int
    chunks_upserted: int
    message: str = "ok"

class AskRequest(BaseModel):
    use_case: str = "github"
    query: str = Field(min_length=1)
    # Optional per-request Groq key (also accepted via X-Groq-Api-Key header)
    groq_api_key: str | None = Field(default=None, min_length=1)
    # Optional Step 2 agentic memory identifiers
    session_id: str | None = None
    user_id: str | None = None

class Citation(BaseModel):
    entity_type: str
    entity_id: str
    title: str | None = None
    url: str | None = None
    snippet: str | None = None


class LLMUsage(BaseModel):
    """Token counts from the LLM provider call (when available)."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class TokenOptimization(BaseModel):
    """Compare optimized (graph+hybrid retrieve) context vs a naive dump of the same retrieve set."""

    optimized_context_tokens: int
    naive_context_tokens: int
    tokens_saved: int
    reduction_pct: float
    note: str = (
        "naive = same retrieved neighborhood/evidence without caps "
        "(full props, more chunks, longer snippets); optimized = production prompt context"
    )


class TokenBreakdown(BaseModel):
    query_tokens: int
    context_tokens: int
    system_tokens: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    source: str = "estimate+provider"
    optimization: TokenOptimization | None = None

class AskResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = 0.0
    graph_path: list[str] = Field(default_factory=list)
    tokens: TokenBreakdown | None = None
    # Optional Step 2 multidirectional routing & agent trace metadata
    route_mode: str | None = None
    model_used: str | None = None
    retries_used: int = 0
    tool_events: list[str] = Field(default_factory=list)
