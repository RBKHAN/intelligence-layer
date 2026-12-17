from core.stores.neo4j_store import Neo4jGraphStore
from core.stores.pinecone_store import PineconeVectorStore

__all__ = ["ChromaVectorStore", "Neo4jGraphStore", "PineconeVectorStore"]


def __getattr__(name: str):
    if name == "ChromaVectorStore":
        from core.stores.chroma_store import ChromaVectorStore

        return ChromaVectorStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
