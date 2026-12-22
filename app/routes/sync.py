import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from app.deps import (
    get_app_settings,
    get_document_sync_service,
    get_sync_service,
    reset_graph_store,
)
from core.config import Settings
from core.models.api import DocumentSyncRequest, SyncRequest, SyncResult
from core.services.sync_service import SyncService
from packs.documents.sync import DocumentSyncService

logger = logging.getLogger(__name__)
router = APIRouter(tags=["sync"])


@router.post("/sync", response_model=SyncResult)
def sync(
    request: SyncRequest | None = None,
    service: SyncService = Depends(get_sync_service),
    settings: Settings = Depends(get_app_settings),
) -> SyncResult:
    account_type = settings.github_account_type.strip().lower()
    if account_type == "org" and not settings.github_org:
        raise HTTPException(status_code=400, detail="GITHUB_ORG is required for org accounts")
    try:
        return service.sync(request or SyncRequest())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — surface sync failures to client
        logger.exception("Sync failed")
        # Drop cached Neo4j client so credential/db fixes apply on retry
        reset_graph_store()
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/sync/documents")
def sync_documents(
    request: DocumentSyncRequest,
    service: DocumentSyncService = Depends(get_document_sync_service),
) -> dict[str, Any]:
    try:
        if request.max_docs is not None:
            return service.sync_folder(
                request.folder_path,
                extract_graph=request.extract_graph,
                max_docs=request.max_docs,
            )
        return service.sync_folder(
            request.folder_path,
            extract_graph=request.extract_graph,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 — surface sync failures to client
        logger.exception("Document sync failed")
        reset_graph_store()
        raise HTTPException(status_code=502, detail=str(exc)) from exc
