"""
Recording & Playback API router.

Provides REST endpoints for:
  • Listing recorded video clips
  • Downloading / streaming recorded clips
  • Recording statistics
  • Alert zone management
  • Manual recording triggers
"""

from __future__ import annotations

import os
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Request, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from survivalence.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/recordings", tags=["recordings"])


# ── Models ────────────────────────────────────────────────────

class ZoneInput(BaseModel):
    zone_id: str
    camera_id: str
    name: str = ""
    zone_type: str = "restricted"  # restricted | loitering | crowd
    polygon: list  # List of [x, y] points (normalized 0-1 or pixel coords)
    max_persons: int = 5
    dwell_time_seconds: int = 120


class ManualRecordRequest(BaseModel):
    camera_id: str
    duration: float = 30.0


class LobbyInput(BaseModel):
    lobby_id: str
    name: str
    camera_ids: List[str]
    description: str = ""


# ── Clip endpoints ────────────────────────────────────────────

@router.get("/clips")
async def list_clips(
    camera_id: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
):
    """List recorded video clips, optionally filtered by camera."""
    from survivalence.detection.recorder import get_recorder
    recorder = get_recorder()
    if not recorder:
        return {"clips": [], "total": 0}

    clips = recorder.list_clips(camera_id=camera_id, limit=limit)
    return {
        "clips": clips,
        "total": len(clips),
    }


@router.get("/clips/{clip_id}")
async def get_clip_info(clip_id: str):
    """Get metadata for a specific clip."""
    from survivalence.detection.recorder import get_recorder
    recorder = get_recorder()
    if not recorder:
        raise HTTPException(404, "Recorder not available")

    for clip in recorder._completed_clips:
        if clip.get("clip_id") == clip_id:
            return clip

    raise HTTPException(404, f"Clip {clip_id} not found")


@router.get("/clips/{clip_id}/download")
async def download_clip(clip_id: str):
    """Download a recorded video clip."""
    from survivalence.detection.recorder import get_recorder
    recorder = get_recorder()
    if not recorder:
        raise HTTPException(404, "Recorder not available")

    for clip in recorder._completed_clips:
        if clip.get("clip_id") == clip_id:
            path = clip.get("path", "")
            if os.path.exists(path):
                return FileResponse(
                    path,
                    media_type="video/x-msvideo",
                    filename=clip.get("filename", "clip.avi"),
                )
            raise HTTPException(404, "Clip file not found on disk")

    raise HTTPException(404, f"Clip {clip_id} not found")


@router.post("/record")
async def manual_record(req: ManualRecordRequest):
    """Manually start recording on a camera."""
    from survivalence.detection.recorder import get_recorder
    recorder = get_recorder()
    if not recorder:
        raise HTTPException(500, "Recorder not available")

    import uuid
    alert_id = f"manual-{uuid.uuid4()}"
    path = recorder.start_recording(
        camera_id=req.camera_id,
        alert_id=alert_id,
        duration=req.duration,
        pre_seconds=5.0,
    )

    return {
        "status": "recording_started",
        "camera_id": req.camera_id,
        "alert_id": alert_id,
        "duration": req.duration,
        "expected_path": path,
    }


@router.get("/stats")
async def recording_stats():
    """Get recording system statistics."""
    from survivalence.detection.recorder import get_recorder
    recorder = get_recorder()
    if not recorder:
        return {"status": "not_available"}

    return recorder.get_stats()


# ── Zone management endpoints ─────────────────────────────────

@router.get("/zones")
async def list_zones():
    """List all configured alert zones."""
    from survivalence.detection.alert_engine import get_alert_engine
    engine = get_alert_engine()
    if not engine:
        return {"zones": []}

    return {"zones": engine.list_zones()}


@router.post("/zones")
async def add_zone(zone: ZoneInput):
    """Add a restricted / loitering / crowd zone."""
    from survivalence.detection.alert_engine import get_alert_engine, RestrictedZone
    engine = get_alert_engine()
    if not engine:
        raise HTTPException(500, "Alert engine not available")

    polygon = [tuple(p) for p in zone.polygon]
    new_zone = RestrictedZone(
        zone_id=zone.zone_id,
        camera_id=zone.camera_id,
        polygon=polygon,
        name=zone.name,
        zone_type=zone.zone_type,
        max_persons=zone.max_persons,
        dwell_time_seconds=zone.dwell_time_seconds,
    )
    engine.add_zone(new_zone)

    return {"status": "created", "zone": engine.list_zones()[-1]}


@router.delete("/zones/{zone_id}")
async def remove_zone(zone_id: str):
    """Remove an alert zone."""
    from survivalence.detection.alert_engine import get_alert_engine
    engine = get_alert_engine()
    if not engine:
        raise HTTPException(500, "Alert engine not available")

    if engine.remove_zone(zone_id):
        return {"status": "deleted", "zone_id": zone_id}
    raise HTTPException(404, f"Zone {zone_id} not found")


# ── Alert engine stats ────────────────────────────────────────

@router.get("/alert-engine/stats")
async def alert_engine_stats():
    """Get alert engine statistics."""
    from survivalence.detection.alert_engine import get_alert_engine
    engine = get_alert_engine()
    if not engine:
        return {"status": "not_available"}

    return engine.get_stats()


# ── Lobby management endpoints ────────────────────────────────

@router.get("/lobbies")
async def list_lobbies():
    """List all camera lobbies."""
    from survivalence.detection.alert_engine import get_alert_engine
    engine = get_alert_engine()
    if not engine:
        return {"lobbies": []}
    return {"lobbies": engine.list_lobbies()}


@router.post("/lobbies")
async def create_lobby(lobby: LobbyInput):
    """Create a new camera lobby (group)."""
    from survivalence.detection.alert_engine import get_alert_engine, CameraLobby
    engine = get_alert_engine()
    if not engine:
        raise HTTPException(500, "Alert engine not available")

    new_lobby = CameraLobby(
        lobby_id=lobby.lobby_id,
        name=lobby.name,
        camera_ids=lobby.camera_ids,
        description=lobby.description,
    )
    engine.add_lobby(new_lobby)
    return {"status": "created", "lobby": new_lobby.to_dict()}


@router.put("/lobbies/{lobby_id}")
async def update_lobby(lobby_id: str, lobby: LobbyInput):
    """Update a camera lobby."""
    from survivalence.detection.alert_engine import get_alert_engine
    engine = get_alert_engine()
    if not engine:
        raise HTTPException(500, "Alert engine not available")

    if engine.update_lobby(lobby_id, camera_ids=lobby.camera_ids, name=lobby.name):
        return {"status": "updated", "lobby_id": lobby_id}
    raise HTTPException(404, f"Lobby {lobby_id} not found")


@router.delete("/lobbies/{lobby_id}")
async def delete_lobby(lobby_id: str):
    """Delete a camera lobby."""
    from survivalence.detection.alert_engine import get_alert_engine
    engine = get_alert_engine()
    if not engine:
        raise HTTPException(500, "Alert engine not available")

    if engine.remove_lobby(lobby_id):
        return {"status": "deleted", "lobby_id": lobby_id}
    raise HTTPException(404, f"Lobby {lobby_id} not found")


# ── Camera-filtered alerts ────────────────────────────────────

@router.get("/alerts/camera/{camera_id}")
async def alerts_by_camera(camera_id: str, limit: int = Query(50, ge=1, le=500)):
    """Get alerts filtered by a specific camera."""
    from survivalence.detection.alert_engine import get_alert_engine
    engine = get_alert_engine()
    if not engine:
        return {"alerts": [], "total": 0}

    alerts = engine.get_alerts_by_camera(camera_id, limit)
    return {"alerts": alerts, "total": len(alerts), "camera_id": camera_id}


@router.get("/alerts/lobby/{lobby_id}")
async def alerts_by_lobby(lobby_id: str, limit: int = Query(50, ge=1, le=500)):
    """Get alerts for all cameras in a lobby."""
    from survivalence.detection.alert_engine import get_alert_engine
    engine = get_alert_engine()
    if not engine:
        return {"alerts": [], "total": 0}

    alerts = engine.get_alerts_by_lobby(lobby_id, limit)
    cameras = engine.get_cameras_in_lobby(lobby_id)
    return {"alerts": alerts, "total": len(alerts), "lobby_id": lobby_id, "cameras": cameras}


@router.get("/alerts/severity/{severity}")
async def alerts_by_severity(severity: str, limit: int = Query(50, ge=1, le=500)):
    """Get alerts filtered by severity level."""
    from survivalence.detection.alert_engine import get_alert_engine
    engine = get_alert_engine()
    if not engine:
        return {"alerts": [], "total": 0}

    alerts = engine.get_alerts_by_severity(severity, limit)
    return {"alerts": alerts, "total": len(alerts), "severity": severity}


@router.get("/alarms")
async def get_alarms(limit: int = Query(50, ge=1, le=200)):
    """Get recent alarm-level alerts (dangerous events)."""
    from survivalence.detection.alert_engine import get_alert_engine
    engine = get_alert_engine()
    if not engine:
        return {"alarms": [], "total": 0}

    alarms = engine.get_alarm_alerts(limit)
    return {"alarms": alarms, "total": len(alarms)}


@router.get("/alerts/all")
async def get_all_alerts(limit: int = Query(100, ge=1, le=500)):
    """Get all active alerts."""
    from survivalence.detection.alert_engine import get_alert_engine
    engine = get_alert_engine()
    if not engine:
        return {"alerts": [], "total": 0}

    alerts = engine.get_active_alerts()[-limit:]
    return {"alerts": alerts, "total": len(alerts)}


@router.get("/alert-engine/alerts")
async def recent_alerts(limit: int = Query(50, ge=1, le=200)):
    """Get recent AI-generated alerts."""
    from survivalence.detection.alert_engine import get_alert_engine
    engine = get_alert_engine()
    if not engine:
        return {"alerts": []}

    alerts = engine.get_active_alerts()
    return {"alerts": alerts[-limit:], "total": len(alerts)}
