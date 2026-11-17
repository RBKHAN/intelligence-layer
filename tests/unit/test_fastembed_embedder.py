from core.clients.fastembed_embedder import FastEmbedEmbedder


def test_fastembed_maps_short_model_name(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    captured: dict[str, str] = {}

    class _FakeModel:
        def embed(self, texts):  # type: ignore[no-untyped-def]
            import numpy as np

            return [np.zeros(384, dtype=float) for _ in texts]

    def _fake_text_embedding(*, model_name: str):  # type: ignore[no-untyped-def]
        captured["model_name"] = model_name
        return _FakeModel()

    monkeypatch.setattr(
        "core.clients.fastembed_embedder.TextEmbedding",
        _fake_text_embedding,
    )
    emb = FastEmbedEmbedder("all-MiniLM-L6-v2")
    assert captured["model_name"] == "sentence-transformers/all-MiniLM-L6-v2"
    vecs = emb.embed(["hello"])
    assert len(vecs) == 1
    assert len(vecs[0]) == 384
