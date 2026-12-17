from core.clients.github_pat import GitHubPatClient
from core.clients.groq_llm import GroqLLMClient

__all__ = ["GitHubPatClient", "GroqLLMClient", "SentenceTransformersEmbedder"]


def __getattr__(name: str):
    if name == "SentenceTransformersEmbedder":
        from core.clients.sentence_transformers_embedder import SentenceTransformersEmbedder

        return SentenceTransformersEmbedder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
