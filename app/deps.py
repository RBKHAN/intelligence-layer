from __future__ import annotations

from functools import lru_cache

from core.clients.github_pat import GitHubPatClient
from core.clients.groq_llm import GroqLLMClient
from core.config import Settings, get_settings
from core.ontology.loader import OntologyRegistry, get_ontology_registry
from core.ports.embedder import Embedder
from core.ports.vector import VectorStore
from core.services.ask_service import AskService
from core.services.sync_service import SyncService
from core.models.api import SyncRequest
# 
from core.optimization.cache import SemanticCache
from core.security import SecurityGuardrail

## from core.stores.chroma_store import ChromaVectorStore
from core.stores.neo4j_store import Neo4jGraphStore
from core.stores.pinecone_store import PineconeVectorStore


from core.memory import LongTermMemoryStore, ShortTermMemoryManager
from core.memory.feedback_store import SQLiteFeedbackStore
from core.optimization.router import QueryRouter
from packs.documents.extractor import DynamicGraphExtractor
from packs.documents.sync import DocumentSyncService

@lru_cache
def get_graph_store() -> Neo4jGraphStore:
    # Bust settings cache so .env edits are visible after process restart / deps reload
    get_settings.cache_clear()
    settings = get_settings()
    return Neo4jGraphStore(
        settings.neo4j_uri,
        settings.neo4j_auth_user,
        settings.neo4j_password,
        database=settings.neo4j_database,
    )


def reset_graph_store() -> None:
    """Close and drop cached Neo4j client (call after credential changes)."""
    if get_graph_store.cache_info().currsize:
        try:
            get_graph_store().close()
        except Exception:  # noqa: BLE001
            pass
    get_graph_store.cache_clear()
    get_settings.cache_clear()


@lru_cache
def get_vector_store() -> VectorStore:
    settings = get_settings()
    backend = (settings.vector_backend or "chroma").strip().lower()
    if backend == "pinecone":
        return PineconeVectorStore(
            api_key=settings.pinecone_api_key,
            index_name=settings.pinecone_index,
            dimension=settings.pinecone_dimension,
            cloud=settings.pinecone_cloud,
            region=settings.pinecone_region,
            create_if_missing=settings.pinecone_create_index,
        )
    if backend == "chroma":
        from core.stores.chroma_store import ChromaVectorStore

        return ChromaVectorStore(
            settings.chroma_collection,
            mode=settings.chroma_mode,
            host=settings.chroma_host,
            port=settings.chroma_port,
            path=settings.chroma_path,
        )
    raise ValueError("VECTOR_BACKEND must be 'chroma' or 'pinecone'")


@lru_cache
def get_embedder() -> Embedder:
    settings = get_settings()
    backend = (settings.embedding_backend or "fastembed").strip().lower()
    model = settings.embedding_model
    if backend in {"fastembed", "onnx"}:
        from core.clients.fastembed_embedder import FastEmbedEmbedder

        return FastEmbedEmbedder(model)
    if backend in {"sentence-transformers", "st", "torch"}:
        from core.clients.sentence_transformers_embedder import SentenceTransformersEmbedder

        return SentenceTransformersEmbedder(model)
    raise ValueError("EMBEDDING_BACKEND must be 'fastembed' or 'sentence-transformers'")

@lru_cache
def get_semantic_cache() -> SemanticCache:
    return SemanticCache(
        embed_fn=get_embedder().embed_query,
        similarity_threshold=0.92,
        ttl_seconds=1800,
    )


@lru_cache
def get_security_guardrail() -> SecurityGuardrail:
    return SecurityGuardrail()

def make_groq_client(
    api_key: str | None = None,
    model: str | None = None,
    *,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    response_format: dict[str, str] | None = None,
) -> GroqLLMClient:
    """Build a Groq client from a per-request key, falling back to GROQ_API_KEY."""
    settings = get_settings()
    key = (api_key or settings.groq_api_key or "").strip()
    if not key:
        raise ValueError(
            "Groq API key required: set groq_api_key in the ask body, "
            "send X-Groq-Api-Key header, or configure GROQ_API_KEY in the server .env"
        )
    return GroqLLMClient(
        key,
        model or settings.groq_model,
        max_tokens=(
            max_tokens if max_tokens is not None else settings.groq_default_max_tokens
        ),
        reasoning_effort=reasoning_effort,
        response_format=response_format,
    )


@lru_cache
def get_github_client() -> GitHubPatClient:
    settings = get_settings()
    if not settings.github_token:
        raise RuntimeError("GITHUB_TOKEN is required")
    return GitHubPatClient(settings.github_token)


def get_sync_service() -> SyncService:
    settings = get_settings()
    account_type = settings.github_account_type.strip().lower()
    if account_type not in {"user", "org"}:
        raise RuntimeError("GITHUB_ACCOUNT_TYPE must be 'user' or 'org'")
    return SyncService(
        tenant_id=settings.tenant_id,
        owner=settings.github_org,
        account_type=account_type,  # type: ignore[arg-type]
        default_since_days=settings.sync_since_days,
        default_repos=settings.github_repos_list,
        ontology_registry=get_ontology_registry(),
        github=get_github_client(),
        graph=get_graph_store(),
        vectors=get_vector_store(),
        embedder=get_embedder(),
        cache=get_semantic_cache(),
    )


def get_document_sync_service() -> DocumentSyncService:
    settings = get_settings()
    extractor: DynamicGraphExtractor | None = None
    if (settings.groq_api_key or "").strip():
        extractor = DynamicGraphExtractor(
            llm=make_groq_client(
                model=settings.groq_extraction_model,
                max_tokens=2048,
                reasoning_effort="low",
                response_format={"type": "json_object"},
            )
        )
    return DocumentSyncService(
        tenant_id=settings.tenant_id,
        graph=get_graph_store(),
        vectors=get_vector_store(),
        embedder=get_embedder(),
        extractor=extractor,
        cache=get_semantic_cache(),
    )


def get_ask_service() -> AskService:
    settings = get_settings()
    return AskService(
        tenant_id=settings.tenant_id,
        ontology_registry=get_ontology_registry(),
        graph=get_graph_store(),
        vectors=get_vector_store(),
        embedder=get_embedder(),
        cache=get_semantic_cache(),
        guardrail=get_security_guardrail(),
        llm_factory=make_groq_client,
        router=get_query_router(),
        short_term=get_short_term_memory(),
        long_term=get_long_term_memory(),
        sync_fn=lambda repos: get_sync_service().sync(SyncRequest(repos=repos)).model_dump(),
        vector_min_score=settings.vector_min_score,
    )

@lru_cache
def get_query_router() -> QueryRouter:
    return QueryRouter()


@lru_cache
def get_short_term_memory() -> ShortTermMemoryManager:
    return ShortTermMemoryManager(db_path="./data/short_term_memory.db")


@lru_cache
def get_long_term_memory() -> LongTermMemoryStore:
    return LongTermMemoryStore(
        db_path="./data/long_term_memory.db",
        embed_fn=get_embedder().embed_query,
    )


@lru_cache
def get_feedback_store() -> SQLiteFeedbackStore:
    settings = get_settings()
    return SQLiteFeedbackStore(db_path=settings.feedback_db_path)

def get_registry() -> OntologyRegistry:
    return get_ontology_registry()


def get_app_settings() -> Settings:
    return get_settings()
