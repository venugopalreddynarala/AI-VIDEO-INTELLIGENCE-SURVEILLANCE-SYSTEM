"""
Analytics API router.

Endpoints for statistics, heatmaps, event frequency, and data export.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Query, Request

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/stats")
async def get_stats(
    request: Request,
    camera_id: Optional[str] = Query(None),
    hours: int = Query(24, ge=1, le=720),
):
    """Get event statistics for a time window."""
    db = request.app.state.db
    if db:
        try:
            return await db.get_event_stats(camera_id=camera_id, hours=hours)
        except Exception as e:
            pass

    # Fallback to risk engine in-memory stats
    pipeline = request.app.state.pipeline
    if pipeline.risk_engine:
        stats = pipeline.risk_engine.get_stats()
        if stats.get("total_alerts", 0) > 0:
            return stats

    # Demo fallback
    from survivalence.api.demo import get_demo_analytics_stats
    return get_demo_analytics_stats()


@router.get("/heatmap/{camera_id}")
async def get_heatmap(camera_id: str, request: Request):
    """Get current movement heatmap for a camera."""
    pipeline = request.app.state.pipeline
    if hasattr(pipeline, 'analytics') and pipeline.analytics:
        heatmap = pipeline.analytics.get_heatmap(camera_id)
        if heatmap is not None:
            return {
                "camera_id": camera_id,
                "data": heatmap.tolist(),
            }
    # Demo fallback
    from survivalence.api.demo import get_demo_heatmap
    return get_demo_heatmap(camera_id)


@router.get("/timeline")
async def get_timeline(
    request: Request,
    camera_id: Optional[str] = Query(None),
    hours: int = Query(24, ge=1, le=24),
    bucket: str = Query("hour"),
    limit: int = Query(200, ge=1, le=1000),
):
    """Get event timeline for replay."""
    db = request.app.state.db
    if db:
        try:
            alerts = await db.get_alerts(
                camera_id=camera_id,
                limit=limit,
            )
            if alerts:
                return {"events": alerts}
        except Exception:
            pass

    pipeline = request.app.state.pipeline
    if pipeline.risk_engine:
        alerts = pipeline.risk_engine.get_alerts(
            camera_id=camera_id, limit=limit
        )
        if alerts:
            return {"events": [a.model_dump() for a in alerts]}

    # Demo fallback – return bucketed timeline data
    from survivalence.api.demo import get_demo_timeline
    return get_demo_timeline(hours)


@router.get("/dwell-times/{camera_id}")
async def get_dwell_times(camera_id: str, request: Request):
    """Get dwell time distribution for a camera."""
    pipeline = request.app.state.pipeline
    tracker = pipeline.trackers.get(camera_id)
    if tracker is None:
        return {"camera_id": camera_id, "dwell_times": []}

    dwell_times = []
    for tid in tracker._first_seen:
        first = tracker._first_seen.get(tid, 0)
        last = tracker._last_seen.get(tid, 0)
        if first > 0 and last > first:
            dwell_times.append({
                "track_id": tid,
                "dwell_seconds": round(last - first, 1),
            })

    return {"camera_id": camera_id, "dwell_times": dwell_times}


@router.get("/performance")
async def get_performance(request: Request):
    """Get system performance metrics."""
    from survivalence.core.perf import perf_monitor
    return perf_monitor.get_system_stats()


@router.get("/export")
async def export_data(
    request: Request,
    camera_id: Optional[str] = Query(None),
    format: str = Query("json"),
):
    """Export analytics data."""
    db = request.app.state.db
    if db:
        try:
            stats = await db.get_event_stats(camera_id=camera_id)
            alerts = await db.get_alerts(camera_id=camera_id, limit=1000)
            return {
                "format": format,
                "stats": stats,
                "alerts": alerts,
            }
        except Exception as e:
            return {"error": str(e)}
    return {"error": "Database not available"}
