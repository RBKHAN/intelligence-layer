from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException

from app.deps import (
    get_feedback_store,
    get_long_term_memory,
    get_security_guardrail,
    get_semantic_cache,
)
from core.memory.feedback_store import SQLiteFeedbackStore
from core.memory.long_term import LongTermMemoryStore
from core.models.api import (
    FeedbackItem,
    FeedbackRequest,
    FeedbackResponse,
    FeedbackStatsResponse,
)
from core.observability import traced
from core.optimization.cache import SemanticCache
from core.security import SecurityGuardrail

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["feedback"])


@traced("feedback_submit", run_type="chain")
def _record_feedback_event(
    request: FeedbackRequest,
    *,
    feedback_store: SQLiteFeedbackStore,
    cache: SemanticCache | None,
    long_term_memory: LongTermMemoryStore | None,
    guardrail: SecurityGuardrail,
) -> FeedbackResponse:
    tenant_id = (request.tenant_id or "default").strip() or "default"
    user_id = (request.user_id or "default").strip() or "default"

    sanitized_correction: str | None = None
    raw_correction = (request.correction or "").strip()
    if raw_correction:
        check = guardrail.inspect_input(raw_correction)
        if not check.allowed:
            raise HTTPException(
                status_code=400,
                detail=check.blocked_reason or "Correction blocked by security guardrail.",
            )
        sanitized_correction = check.sanitized_text.strip() or None

    cache_invalidated = False
    memory_saved = False

    if request.rating == "down":
        if cache is not None:
            cache.invalidate_tenant(tenant_id)
            cache_invalidated = True
        if sanitized_correction is not None and long_term_memory is not None:
            fact = f"User correction for '{request.query}': {sanitized_correction}"
            long_term_memory.save_fact(
                tenant_id=tenant_id,
                user_id=user_id,
                fact=fact,
                category="user_correction",
            )
            memory_saved = True

    saved = feedback_store.record(
        tenant_id=tenant_id,
        user_id=user_id,
        query=request.query,
        answer=request.answer,
        rating=request.rating,
        correction=sanitized_correction,
        use_case=request.use_case,
        route=request.route,
        cache_invalidated=cache_invalidated,
        memory_saved=memory_saved,
    )

    return FeedbackResponse(
        feedback_id=saved.feedback_id,
        rating=saved.rating,  # type: ignore[arg-type]
        cache_invalidated=saved.cache_invalidated,
        memory_saved=saved.memory_saved,
        created_at=saved.created_at,
    )


@router.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(
    request: FeedbackRequest,
    feedback_store: SQLiteFeedbackStore = Depends(get_feedback_store),
    cache: SemanticCache | None = Depends(get_semantic_cache),
    long_term_memory: LongTermMemoryStore | None = Depends(get_long_term_memory),
    guardrail: SecurityGuardrail = Depends(get_security_guardrail),
) -> FeedbackResponse:
    try:
        return _record_feedback_event(
            request,
            feedback_store=feedback_store,
            cache=cache,
            long_term_memory=long_term_memory,
            guardrail=guardrail,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Feedback submission failed")
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/feedback/stats", response_model=FeedbackStatsResponse)
def get_feedback_stats(
    tenant_id: str = "default",
    limit: int = 10,
    feedback_store: SQLiteFeedbackStore = Depends(get_feedback_store),
) -> FeedbackStatsResponse:
    clean_tenant = (tenant_id or "default").strip() or "default"
    clamped_limit = max(1, min(limit, 200))
    stats = feedback_store.get_stats(clean_tenant)
    recent_records = feedback_store.list_recent(tenant_id=clean_tenant, limit=clamped_limit)

    return FeedbackStatsResponse(
        tenant_id=clean_tenant,
        total=stats.total,
        thumbs_up=stats.thumbs_up,
        thumbs_down=stats.thumbs_down,
        corrections_count=stats.corrections_count,
        approval_rate=stats.approval_rate,
        recent=[
            FeedbackItem(
                feedback_id=rec.feedback_id,
                tenant_id=rec.tenant_id,
                user_id=rec.user_id,
                query=rec.query,
                answer=rec.answer,
                rating=rec.rating,  # type: ignore[arg-type]
                correction=rec.correction,
                use_case=rec.use_case,
                route=rec.route,
                cache_invalidated=rec.cache_invalidated,
                memory_saved=rec.memory_saved,
                created_at=rec.created_at,
            )
            for rec in recent_records
        ],
    )
