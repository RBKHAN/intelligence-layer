from core.ontology.loader import OntologyRegistry


def test_load_github_ontology(ontology_registry: OntologyRegistry) -> None:
    ontology = ontology_registry.load("github")
    assert ontology.id == "github.v1"
    assert ontology.use_case == "github"
    assert "Repository" in ontology.entity_names()
    assert "OWNS" in ontology.relation_names()


def test_missing_use_case(ontology_registry: OntologyRegistry) -> None:
    try:
        ontology_registry.load("support")
        raise AssertionError("expected KeyError")
    except KeyError:
        pass


def test_list_use_cases(ontology_registry: OntologyRegistry) -> None:
    assert "github" in ontology_registry.list_use_cases()
