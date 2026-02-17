"""
Review API router - Human-in-the-loop review pipeline.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

router = APIRouter(prefix="/review", tags=["review"])


class ReviewDecision(BaseModel):
    label: str  # true_positive | false_positive | uncertain
    reviewer: str


@router.get("/queue")
async def get_review_queue(
    request: Request,
    status: str = Query("pending"),
    limit: int = Query(50, ge=1, le=200),
):
    """Get items pending human review."""
    db = request.app.state.db
    if db is None:
        return {"items": [], "message": "Database not available"}

    try:
        items = await db.get_review_queue(status=status, limit=limit)
        return {"items": items, "total": len(items)}
    except Exception as e:
        return {"items": [], "error": str(e)}


@router.post("/queue/{item_id}")
async def review_item(
    item_id: str,
    decision: ReviewDecision,
    request: Request,
):
    """Submit a review decision for a queued item."""
    db = request.app.state.db
    if db is None:
        raise HTTPException(status_code=503, detail="Database not available")

    try:
        success = await db.review_item(item_id, decision.label, decision.reviewer)
        if not success:
            raise HTTPException(status_code=404, detail="Review item not found")
        return {"status": "reviewed", "item_id": item_id, "label": decision.label}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats")
async def review_stats(request: Request):
    """Get review queue statistics."""
    db = request.app.state.db
    if db is None:
        return {"message": "Database not available"}

    try:
        pending = await db.get_review_queue(status="pending", limit=1000)
        reviewed = await db.get_review_queue(status="reviewed", limit=1000)

        label_counts = {}
        for item in reviewed:
            label = item.get("label", "unknown")
            label_counts[label] = label_counts.get(label, 0) + 1

        return {
            "pending_count": len(pending),
            "reviewed_count": len(reviewed),
            "labels": label_counts,
        }
    except Exception as e:
        return {"error": str(e)}
