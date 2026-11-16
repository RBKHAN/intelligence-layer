from pydantic import BaseModel, Field


class EntityType(BaseModel):
    name: str
    description: str = ""
    properties: dict[str, str] = Field(default_factory=dict)
    aliases: list[str] = Field(default_factory=list)


class RelationType(BaseModel):
    name: str
    from_type: str = Field(alias="from")
    to_type: str = Field(alias="to")
    description: str = ""

    model_config = {"populate_by_name": True}


class Ontology(BaseModel):
    id: str
    version: str
    use_case: str
    description: str = ""
    entity_types: list[EntityType]
    relation_types: list[RelationType]

    def entity_names(self) -> set[str]:
        return {e.name for e in self.entity_types}

    def relation_names(self) -> set[str]:
        return {r.name for r in self.relation_types}

    def validate_payload_types(self, entity_type: str | None = None, relation_type: str | None = None) -> None:
        if entity_type is not None and entity_type not in self.entity_names():
            raise ValueError(f"Unknown entity type '{entity_type}' for ontology {self.id}")
        if relation_type is not None and relation_type not in self.relation_names():
            raise ValueError(f"Unknown relation type '{relation_type}' for ontology {self.id}")
