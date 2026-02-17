"""
Alerts API router.

Endpoints for querying, acknowledging, resolving, and managing alerts.
"""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from survivalence.core.models import AlertSchema, AlertStatus, EventType, Severity

router = APIRouter(prefix="/alerts", tags=["alerts"])


@router.get("/", response_model=List[AlertSchema])
async def list_alerts(
    request: Request,
    camera_id: Optional[str] = Query(None),
    event_type: Optional[EventType] = Query(None),
    severity: Optional[Severity] = Query(None),
    status: Optional[AlertStatus] = Query(None),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    """List alerts with optional filters."""
    risk_engine = request.app.state.pipeline.risk_engine

    # In-memory query from risk engine
    alerts = risk_engine.get_alerts(
        camera_id=camera_id,
        event_type=event_type,
        min_severity=severity,
        limit=limit,
    ) if risk_engine else []

    # Also try database if available
    db = request.app.state.db
    if db:
        try:
            db_alerts = await db.get_alerts(
                camera_id=camera_id,
                event_type=event_type.value if event_type else None,
                severity=severity.value if severity else None,
                status=status.value if status else None,
                limit=limit,
                offset=offset,
            )
            return db_alerts
        except Exception:
            pass

    # Demo fallback: return simulated alerts when none exist
    if not alerts:
        from survivalence.api.demo import get_demo_alerts
        return get_demo_alerts(limit)

    return alerts


@router.get("/active", response_model=List[AlertSchema])
async def active_alerts(request: Request):
    """Get all currently active alerts."""
    risk_engine = request.app.state.pipeline.risk_engine
    return [a.to_schema() for a in risk_engine.active_alerts]


@router.get("/stats")
async def alert_stats(request: Request):
    """Get alert statistics."""
    risk_engine = request.app.state.pipeline.risk_engine
    if risk_engine:
        stats = risk_engine.get_stats()
        if stats.get("total_alerts", 0) > 0:
            return stats
    # Demo fallback
    from survivalence.api.demo import get_demo_alert_stats
    return get_demo_alert_stats()


@router.post("/{alert_id}/acknowledge")
async def acknowledge_alert(alert_id: str, request: Request, user: str = ""):
    """Acknowledge an alert."""
    risk_engine = request.app.state.pipeline.risk_engine
    success = risk_engine.acknowledge_alert(alert_id, user)

    if not success:
        raise HTTPException(status_code=404, detail="Alert not found")

    # Persist to database
    db = request.app.state.db
    if db:
        await db.update_alert_status(alert_id, "acknowledged", user)

    return {"status": "acknowledged", "alert_id": alert_id}


@router.post("/{alert_id}/resolve")
async def resolve_alert(alert_id: str, request: Request, user: str = ""):
    """Resolve an alert."""
    risk_engine = request.app.state.pipeline.risk_engine
    success = risk_engine.resolve_alert(alert_id, user)

    if not success:
        raise HTTPException(status_code=404, detail="Alert not found")

    db = request.app.state.db
    if db:
        await db.update_alert_status(alert_id, "resolved", user)

    return {"status": "resolved", "alert_id": alert_id}


@router.post("/{alert_id}/false-alarm")
async def mark_false_alarm(alert_id: str, request: Request, user: str = ""):
    """Mark an alert as false alarm."""
    risk_engine = request.app.state.pipeline.risk_engine
    success = risk_engine.mark_false_alarm(alert_id, user)

    if not success:
        raise HTTPException(status_code=404, detail="Alert not found")

    db = request.app.state.db
    if db:
        await db.update_alert_status(alert_id, "false_alarm", user)

    return {"status": "false_alarm", "alert_id": alert_id}
