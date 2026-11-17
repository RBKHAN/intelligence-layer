from __future__ import annotations

from types import SimpleNamespace

from core.models.graph import EvidenceChunk
from core.stores.pinecone_store import PineconeVectorStore


class _FakeIndex:
    def __init__(self) -> None:
        self.upserts: list[dict] = []
        self.queries: list[dict] = []

    def upsert(self, *, vectors, namespace):  # type: ignore[no-untyped-def]
        self.upserts.append({"vectors": vectors, "namespace": namespace})
        return SimpleNamespace(upserted_count=len(vectors))

    def query(self, **kwargs):  # type: ignore[no-untyped-def]
        self.queries.append(kwargs)
        return SimpleNamespace(
            matches=[
                SimpleNamespace(
                    id="c1",
                    metadata={
                        "entity_type": "Path",
                        "entity_id": "repo:README.md",
                        "text": "hello",
                        "url": "https://example.com",
                        "repo": "acme/app",
                        "title": "README",
                    },
                )
            ]
        )


def test_pinecone_upsert_and_query(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    fake_index = _FakeIndex()

    class _FakePC:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key

        def list_indexes(self):  # type: ignore[no-untyped-def]
            return SimpleNamespace(names=lambda: ["intelligence-layer"])

        def Index(self, name: str):  # noqa: N802
            assert name == "intelligence-layer"
            return fake_index

    monkeypatch.setattr("core.stores.pinecone_store.Pinecone", _FakePC)

    store = PineconeVectorStore(
        api_key="pcsk_test",
        index_name="intelligence-layer",
        dimension=3,
        create_if_missing=False,
    )
    n = store.upsert(
        "default",
        [
            EvidenceChunk(
                chunk_id="c1",
                entity_type="Path",
                entity_id="repo:README.md",
                text="hello",
                url="https://example.com",
                repo="acme/app",
                title="README",
            )
        ],
        [[0.1, 0.2, 0.3]],
    )
    assert n == 1
    assert fake_index.upserts[0]["namespace"] == "default"

    hits = store.query("default", [0.1, 0.2, 0.3], top_k=4)
    assert len(hits) == 1
    assert hits[0].chunk_id == "c1"
    assert hits[0].text == "hello"
