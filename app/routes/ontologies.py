from fastapi import APIRouter, Depends, HTTPException

from app.deps import get_registry
from core.ontology.loader import OntologyRegistry
from core.ontology.models import Ontology

router = APIRouter(tags=["ontologies"])


@router.get("/ontologies/{use_case}", response_model=Ontology)
def get_ontology(use_case: str, registry: OntologyRegistry = Depends(get_registry)) -> Ontology:
    try:
        return registry.load(use_case)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
