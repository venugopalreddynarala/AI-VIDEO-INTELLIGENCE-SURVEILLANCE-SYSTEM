"""
Video streaming WebSocket endpoint and camera source management API.

Provides:
  • /ws/video/{camera_id}   — WebSocket that pushes JPEG base64 frames
  • /api/video/sources       — List configured camera sources & status
  • /api/video/sources       — POST to add a new camera source at runtime
  • /api/video/snapshot/{id} — GET a single JPEG snapshot
"""

from __future__ import annotations

import base64
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from survivalence.core.logging import get_logger
from survivalence.ingestion.frame_streamer import _video_clients, FrameStreamer

logger = get_logger(__name__)

router = APIRouter(tags=["video"])


# ── WebSocket: live video frames ────────────────────────────

@router.websocket("/ws/video/{camera_id}")
async def websocket_video(websocket: WebSocket, camera_id: str):
    """Stream JPEG frames as base64 text over WebSocket.

    Client receives raw base64 strings. Prepend
    'data:image/jpeg;base64,' to display in <img>.
    """
    await websocket.accept()

    if camera_id not in _video_clients:
        _video_clients[camera_id] = set()
    _video_clients[camera_id].add(websocket)

    logger.info("Video WebSocket connected", camera_id=camera_id)

    try:
        while True:
            await websocket.receive_text()  # keepalive / client messages
    except WebSocketDisconnect:
        _video_clients.get(camera_id, set()).discard(websocket)
        logger.info("Video WebSocket disconnected", camera_id=camera_id)
    except Exception:
        _video_clients.get(camera_id, set()).discard(websocket)


# ── REST: camera source management ──────────────────────────

class AddSourceRequest(BaseModel):
    camera_id: str
    name: str = ""
    source_type: str = "rtsp"       # rtsp, webcam, file, mjpeg, hls, cloud
    uri: str = ""
    fps_target: int = 15
    resolution_w: int = 640
    resolution_h: int = 360
    api_key: str = ""
    api_secret: str = ""
    platform: str = ""              # verkada, eagle_eye, rhombus, angelcam


@router.get("/api/video/sources")
async def list_sources(request: Request):
    """List all configured camera sources and their connection status."""
    streamer: Optional[FrameStreamer] = getattr(request.app.state, "frame_streamer", None)
    if not streamer:
        return {"sources": [], "message": "Frame streamer not initialized"}
    return {"sources": streamer.get_status()}


@router.post("/api/video/sources")
async def add_source(request: Request, body: AddSourceRequest):
    """Add a new camera source at runtime.

    The source will begin capturing immediately.
    """
    from survivalence.ingestion.sources import SourceConfig, SourceType
    from survivalence.ingestion.frame_streamer import CaptureThread

    streamer: Optional[FrameStreamer] = getattr(request.app.state, "frame_streamer", None)
    if not streamer:
        raise HTTPException(500, "Frame streamer not initialized")

    try:
        st = SourceType(body.source_type)
    except ValueError:
        raise HTTPException(400, f"Invalid source_type: {body.source_type}")

    config = SourceConfig(
        camera_id=body.camera_id,
        name=body.name,
        source_type=st,
        uri=body.uri,
        fps_target=body.fps_target,
        resolution=(body.resolution_w, body.resolution_h),
        api_key=body.api_key,
        api_secret=body.api_secret,
        platform=body.platform,
    )

    streamer.add_source(config)

    # Start capture thread for the new source
    source = streamer.sources.get(body.camera_id)
    if source:
        thread = CaptureThread(source)
        thread.start()
        streamer.threads[body.camera_id] = thread

    return {
        "status": "ok",
        "camera_id": body.camera_id,
        "source_type": body.source_type,
        "message": f"Source added. Capture thread started for {body.camera_id}",
    }


@router.get("/api/video/snapshot/{camera_id}")
async def get_snapshot(request: Request, camera_id: str):
    """Get a single JPEG snapshot from a camera source.

    Returns base64-encoded JPEG in JSON.
    """
    from survivalence.ingestion.sources import encode_frame_jpeg

    streamer: Optional[FrameStreamer] = getattr(request.app.state, "frame_streamer", None)
    if not streamer:
        raise HTTPException(503, "Frame streamer not available")

    source = streamer.sources.get(camera_id)
    if not source:
        raise HTTPException(404, f"No source for camera {camera_id}")

    frame = source.latest_frame
    if frame is None:
        raise HTTPException(503, f"No frame available for {camera_id}")

    jpg = encode_frame_jpeg(frame, quality=80)
    b64 = base64.b64encode(jpg).decode("ascii")
    return {
        "camera_id": camera_id,
        "frame_base64": b64,
        "content_type": "image/jpeg",
    }


@router.get("/api/video/detector")
async def detector_info(request: Request):
    """Get info about the real-time AI detector."""
    streamer: Optional[FrameStreamer] = getattr(request.app.state, "frame_streamer", None)
    if not streamer:
        return {"loaded": False, "message": "Frame streamer not initialized"}
    det = streamer._detector
    if not det:
        return {"loaded": False, "message": "Detector not loaded yet (may still be loading)"}
    return det.get_info()


@router.delete("/api/video/sources/{camera_id}")
async def remove_source(request: Request, camera_id: str):
    """Remove a camera source and stop its capture thread."""
    streamer: Optional[FrameStreamer] = getattr(request.app.state, "frame_streamer", None)
    if not streamer:
        raise HTTPException(500, "Frame streamer not initialized")

    if camera_id not in streamer.sources:
        raise HTTPException(404, f"Camera {camera_id} not found")

    # Stop capture thread
    thread = streamer.threads.pop(camera_id, None)
    if thread:
        thread.stop()
        try:
            thread.join(timeout=3)
        except Exception:
            pass

    # Remove source
    source = streamer.sources.pop(camera_id, None)
    if source:
        try:
            source.close()
        except Exception:
            pass

    logger.info("Camera source removed", camera_id=camera_id)
    return {"status": "removed", "camera_id": camera_id}


@router.get("/api/video/discover-webcams")
async def discover_webcams():
    """Discover available webcam devices on the system."""
    import cv2
    found = []
    for idx in range(5):  # Check first 5 indices
        try:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    h, w = frame.shape[:2]
                    found.append({
                        "index": idx,
                        "resolution": f"{w}x{h}",
                        "suggested_id": f"webcam-{idx}",
                    })
                cap.release()
        except Exception:
            pass

    return {"webcams": found, "count": len(found)}
