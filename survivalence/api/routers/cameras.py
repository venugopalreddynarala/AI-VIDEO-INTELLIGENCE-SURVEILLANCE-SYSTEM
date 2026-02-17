"""
Cameras API router.

Endpoints for camera management and real-time status.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from survivalence.core.models import CameraStatsSchema

router = APIRouter(prefix="/cameras", tags=["cameras"])


class RestrictedZoneInput(BaseModel):
    zone_id: str
    polygon: list  # List of [x, y] points
    camera_id: str


@router.get("/", response_model=List[CameraStatsSchema])
async def list_cameras(request: Request):
    """List all cameras with real-time statistics."""
    pipeline = request.app.state.pipeline
    from survivalence.core.perf import perf_monitor

    cameras = []
    if pipeline.ingestion:
        for cam_id in pipeline.ingestion.camera_ids:
            source = pipeline.ingestion.get_source(cam_id)
            metrics = perf_monitor.get_or_create(cam_id)
            risk_stats = pipeline.risk_engine.get_stats() if pipeline.risk_engine else {}

            cameras.append(CameraStatsSchema(
                camera_id=cam_id,
                name=source.name if source else cam_id,
                fps=round(metrics.fps, 1),
                latency_ms=round(metrics.avg_latency_ms, 1),
                total_detections=metrics.frame_count,
                active_tracks=pipeline.trackers.get(cam_id, None).active_track_count
                if cam_id in pipeline.trackers else 0,
                alerts_last_hour=risk_stats.get("total_alerts", 0),
                uptime_seconds=round(metrics.uptime, 1),
                status="active" if source and source.is_opened else "offline",
            ))

    # Demo fallback: return simulated cameras when none are active
    if not cameras:
        from survivalence.api.demo import get_demo_cameras
        return get_demo_cameras()

    return cameras


@router.get("/{camera_id}")
async def get_camera(camera_id: str, request: Request):
    """Get detailed status for a specific camera."""
    # First check simulation engine (demo mode)
    sim = getattr(request.app.state, "simulation", None)
    if sim and camera_id in sim.latest_state:
        return sim.latest_state[camera_id]

    pipeline = request.app.state.pipeline
    from survivalence.core.perf import perf_monitor

    source = pipeline.ingestion.get_source(camera_id) if pipeline.ingestion else None
    if source is None:
        raise HTTPException(status_code=404, detail=f"Camera {camera_id} not found")

    metrics = perf_monitor.get_or_create(camera_id)
    tracker = pipeline.trackers.get(camera_id)

    return {
        "camera_id": camera_id,
        "name": source.name,
        "type": source.config.type,
        "resolution": source.resolution,
        "status": "active" if source.is_opened else "offline",
        "metrics": metrics.to_dict(),
        "active_tracks": tracker.active_track_count if tracker else 0,
    }


@router.get("/{camera_id}/stream-state")
async def get_camera_stream_state(camera_id: str, request: Request):
    """Get latest detection state for a camera (REST polling fallback).

    Returns real AI detections if available, else simulation state.
    """
    # First check for real AI detections from frame_streamer
    streamer = getattr(request.app.state, "frame_streamer", None)
    if streamer:
        det = streamer.get_latest_detections(camera_id)
        if det:
            return det

    # Fallback to simulation state
    sim = getattr(request.app.state, "simulation", None)
    if sim and camera_id in sim.latest_state:
        return sim.latest_state[camera_id]

    return {"camera_id": camera_id, "tracks": [], "fps": 0, "latency_ms": 0, "active_tracks": 0, "ai_active": False}


@router.get("/{camera_id}/tracks")
async def get_camera_tracks(camera_id: str, request: Request):
    """Get current tracked objects for a camera."""
    cache = request.app.state.cache
    if cache and cache.is_connected:
        tracks = await cache.get_tracks(camera_id)
        if tracks:
            return tracks

    # Fallback to tracker state
    pipeline = request.app.state.pipeline
    tracker = pipeline.trackers.get(camera_id)
    if tracker is None:
        raise HTTPException(status_code=404, detail="Camera not found")

    # Return basic track info
    return [
        {
            "track_id": tid,
            "bbox": [t.state_bbox.x1, t.state_bbox.y1,
                      t.state_bbox.x2, t.state_bbox.y2],
            "class": t.class_name,
            "age": t.age,
        }
        for tid, t in tracker._trackers.items()
    ]


@router.post("/zones")
async def add_restricted_zone(zone: RestrictedZoneInput, request: Request):
    """Add a restricted zone to a camera."""
    pipeline = request.app.state.pipeline
    if pipeline.behavior_analyzer:
        detector = pipeline.behavior_analyzer.get_restricted_zone_detector()
        polygon = [tuple(p) for p in zone.polygon]
        detector.add_zone(zone.zone_id, polygon, zone.camera_id)
        return {"status": "created", "zone_id": zone.zone_id}
    raise HTTPException(status_code=500, detail="Behavior analyzer not available")


@router.delete("/zones/{zone_id}")
async def remove_restricted_zone(zone_id: str, request: Request):
    """Remove a restricted zone."""
    pipeline = request.app.state.pipeline
    if pipeline.behavior_analyzer:
        detector = pipeline.behavior_analyzer.get_restricted_zone_detector()
        detector.remove_zone(zone_id)
        return {"status": "deleted", "zone_id": zone_id}
    raise HTTPException(status_code=500, detail="Behavior analyzer not available")
