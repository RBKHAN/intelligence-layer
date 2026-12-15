from typing import Any

from pydantic import BaseModel, Field


class GraphNode(BaseModel):
    entity_type: str
    entity_id: str
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    relation_type: str
    from_type: str
    from_id: str
    to_type: str
    to_id: str
    properties: dict[str, Any] = Field(default_factory=dict)


class EvidenceChunk(BaseModel):
    chunk_id: str
    entity_type: str
    entity_id: str
    text: str
    url: str | None = None
    repo: str | None = None
    title: str | None = None
    score: float | None = None


class GraphPayload(BaseModel):
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    evidence: list[EvidenceChunk] = Field(default_factory=list)
