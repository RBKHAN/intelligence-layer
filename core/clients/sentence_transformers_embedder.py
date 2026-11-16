from __future__ import annotations

import os

from sentence_transformers import SentenceTransformer


class SentenceTransformersEmbedder:
    def __init__(self, model_name: str) -> None:
        # Force CPU so ZeroGPU Spaces do not trip CUDA init outside @spaces.GPU.
        device = os.getenv("TORCH_DEVICE", "cpu")
        self._model = SentenceTransformer(model_name, device=device)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]
