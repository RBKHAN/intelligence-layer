from __future__ import annotations

from fastembed import TextEmbedding


class FastEmbedEmbedder:
    """ONNX embedder — fits Render free (512MB); no PyTorch."""

    def __init__(self, model_name: str) -> None:
        # Map short names to FastEmbed catalog ids
        name = (model_name or "").strip()
        if name in {"", "all-MiniLM-L6-v2"}:
            name = "sentence-transformers/all-MiniLM-L6-v2"
        elif "/" not in name:
            name = f"sentence-transformers/{name}"
        self._model = TextEmbedding(model_name=name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [vec.tolist() for vec in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]
