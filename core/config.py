from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    tenant_id: str = "default"
    github_token: str = ""
    # For personal accounts: set to your GitHub username. For orgs: org login.
    github_org: str = ""
    # "user" = personal account repos; "org" = organization repos
    github_account_type: str = "user"
    # Comma-separated full names (owner/repo). If set, Sync only ingests these.
    github_repos: str = ""
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    groq_extraction_model: str = "openai/gpt-oss-20b"
    groq_default_max_tokens: int = 1024
    # fastembed = ONNX (Render free); sentence-transformers = local/torch
    embedding_backend: str = "fastembed"
    embedding_model: str = "all-MiniLM-L6-v2"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    # Alias used by Aura downloadable .env files
    neo4j_username: str | None = None
    neo4j_password: str = "password"
    neo4j_database: str = "neo4j"

    @property
    def neo4j_auth_user(self) -> str:
        # Aura downloadable env uses NEO4J_USERNAME (sometimes instance id, sometimes neo4j)
        return self.neo4j_username or self.neo4j_user or "neo4j"

    @property
    def github_repos_list(self) -> list[str] | None:
        raw = (self.github_repos or "").strip()
        if not raw:
            return None
        parts = [p.strip() for p in raw.replace("\n", ",").split(",") if p.strip()]
        return parts or None
    # chroma | pinecone — pinecone for cloud deploy (Neo4j Aura + Pinecone)
    vector_backend: str = "chroma"
    # http = Chroma server (local docker-compose); persistent = embedded disk
    chroma_mode: str = "http"
    chroma_host: str = "localhost"
    chroma_port: int = 8001
    chroma_path: str = "./data/chroma"
    chroma_collection: str = "evidence"
    # Pinecone (all-MiniLM-L6-v2 => 384 dims, cosine)
    pinecone_api_key: str = ""
    pinecone_index: str = "intelligence-layer"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_dimension: int = 384
    pinecone_create_index: bool = True
    vector_min_score: float = 0.35
    sync_since_days: int = 90
    ontology_dir: str = "packs"
    feedback_db_path: str = "data/feedback.db"


@lru_cache
def get_settings() -> Settings:
    return Settings()
