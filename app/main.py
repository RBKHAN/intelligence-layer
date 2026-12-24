from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.deps import get_github_client, get_graph_store
from app.routes import build_api_router
from app.routes.feedback import router as feedback_router

logging.basicConfig(level=logging.INFO)

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    for factory in (get_graph_store, get_github_client):
        if factory.cache_info().currsize == 0:
            continue
        try:
            factory().close()
        except Exception:  # noqa: BLE001
            logging.debug("Skip close for %s", factory.__name__, exc_info=True)


app = FastAPI(
    title="Intelligence Layer",
    version="0.1.0",
    description="Modular intelligence layer MVP — GitHub read-only Q&A",
    lifespan=lifespan,
)
app.include_router(build_api_router())
app.include_router(feedback_router)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
