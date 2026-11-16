from fastapi import APIRouter

from app.routes.ask import router as ask_router
from app.routes.health import router as health_router
from app.routes.ontologies import router as ontologies_router
from app.routes.sync import router as sync_router


def build_api_router() -> APIRouter:
    router = APIRouter()
    router.include_router(health_router)
    router.include_router(ontologies_router, prefix="/v1")
    router.include_router(sync_router, prefix="/v1")
    router.include_router(ask_router, prefix="/v1")
    return router
