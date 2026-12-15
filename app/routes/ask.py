import json

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import StreamingResponse

from app.deps import get_ask_service
from core.models.api import AskRequest, AskResponse
from core.services.ask_service import AskService
from app.deps import get_ask_service, get_semantic_cache

router = APIRouter(tags=["ask"])


def _with_groq_header(request: AskRequest, x_groq_api_key: str | None) -> AskRequest:
    if x_groq_api_key and x_groq_api_key.strip():
        return request.model_copy(update={"groq_api_key": x_groq_api_key.strip()})
    return request


@router.post("/ask", response_model=AskResponse)
def ask(
    request: AskRequest,
    service: AskService = Depends(get_ask_service),
    x_groq_api_key: str | None = Header(default=None, alias="X-Groq-Api-Key"),
) -> AskResponse:
    request = _with_groq_header(request, x_groq_api_key)
    try:
        return service.ask(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/ask/stream")
def ask_stream(
    request: AskRequest,
    service: AskService = Depends(get_ask_service),
    x_groq_api_key: str | None = Header(default=None, alias="X-Groq-Api-Key"),
) -> StreamingResponse:
    request = _with_groq_header(request, x_groq_api_key)

    def event_generator():
        for event in service.ask_stream(request):
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

@router.get("/cache/stats")
def cache_stats() -> dict:
    return get_semantic_cache().stats()