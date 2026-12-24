from __future__ import annotations

import os

os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from pathlib import Path

import pytest

from core.ontology.loader import OntologyRegistry


@pytest.fixture
def packs_root() -> Path:
    return Path(__file__).resolve().parents[1] / "packs"


@pytest.fixture
def ontology_registry(packs_root: Path) -> OntologyRegistry:
    return OntologyRegistry(packs_root=packs_root)
