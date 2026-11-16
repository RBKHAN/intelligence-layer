from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

from core.config import get_settings
from core.ontology.models import Ontology


class OntologyRegistry:
    """Loads fixed per-use-case ontologies from pack YAML files."""

    def __init__(self, packs_root: Path | None = None) -> None:
        settings = get_settings()
        self._packs_root = packs_root or Path(settings.ontology_dir)
        self._cache: dict[str, Ontology] = {}

    def _path_for(self, use_case: str) -> Path:
        return self._packs_root / use_case / "ontology.yaml"

    def invalidate(self, use_case: str | None = None) -> None:
        if use_case is None:
            self._cache.clear()
        else:
            self._cache.pop(use_case, None)

    def load(self, use_case: str) -> Ontology:
        # Always reload from disk in MVP so ontology.yaml edits apply after sync/ask
        path = self._path_for(use_case)
        if not path.exists():
            raise KeyError(f"No ontology registered for use_case '{use_case}' at {path}")
        with path.open(encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        ontology = Ontology.model_validate(raw)
        if ontology.use_case != use_case:
            raise ValueError(
                f"Ontology use_case mismatch: file declares '{ontology.use_case}', expected '{use_case}'"
            )
        self._validate_relations(ontology)
        self._cache[use_case] = ontology  # retained for list/debug; load always re-reads file
        return ontology

    @staticmethod
    def _validate_relations(ontology: Ontology) -> None:
        entities = ontology.entity_names()
        for rel in ontology.relation_types:
            if rel.from_type not in entities:
                raise ValueError(
                    f"Relation {rel.name} from_type '{rel.from_type}' not in entity_types"
                )
            if rel.to_type not in entities:
                raise ValueError(f"Relation {rel.name} to_type '{rel.to_type}' not in entity_types")

    def list_use_cases(self) -> list[str]:
        if not self._packs_root.exists():
            return []
        return sorted(
            p.name
            for p in self._packs_root.iterdir()
            if p.is_dir() and (p / "ontology.yaml").exists()
        )


@lru_cache
def get_ontology_registry() -> OntologyRegistry:
    return OntologyRegistry()
