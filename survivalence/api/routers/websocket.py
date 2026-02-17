"""
WebSocket router for real-time streaming.

Provides live alert stream and frame metadata to the dashboard.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Set

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from survivalence.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["websocket"])

# Connected WebSocket clients
_alert_clients: Set[WebSocket] = set()
_stream_clients: dict[str, Set[WebSocket]] = {}


@router.websocket("/ws/alerts")
async def websocket_alerts(websocket: WebSocket):
    """WebSocket endpoint for real-time alert streaming.

    Clients connected here receive JSON alert objects as they fire.
    """
    await websocket.accept()
    _alert_clients.add(websocket)
    logger.info("Alert WebSocket client connected",
                total_clients=len(_alert_clients))

    try:
        while True:
            # Keep connection alive, handle any client messages
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        _alert_clients.discard(websocket)
        logger.info("Alert WebSocket client disconnected")


@router.websocket("/ws/stream/{camera_id}")
async def websocket_stream(websocket: WebSocket, camera_id: str):
    """WebSocket endpoint for camera detection data.

    Receives real AI detection tracks from the frame streamer (YOLOv8)
    or simulation engine. The dashboard uses this to overlay bounding boxes.
    """
    await websocket.accept()

    if camera_id not in _stream_clients:
        _stream_clients[camera_id] = set()
    _stream_clients[camera_id].add(websocket)

    # Also register in frame_streamer's detection clients for real AI data
    try:
        from survivalence.ingestion.frame_streamer import _detection_clients
        if camera_id not in _detection_clients:
            _detection_clients[camera_id] = set()
        _detection_clients[camera_id].add(websocket)
    except Exception:
        pass

    logger.info("Stream WebSocket connected", camera_id=camera_id)

    try:
        # Keep the connection alive — data is pushed by the frame streamer / simulation engine
        while True:
            await websocket.receive_text()

    except WebSocketDisconnect:
        _stream_clients.get(camera_id, set()).discard(websocket)
        try:
            from survivalence.ingestion.frame_streamer import _detection_clients
            _detection_clients.get(camera_id, set()).discard(websocket)
        except Exception:
            pass
        logger.info("Stream WebSocket disconnected", camera_id=camera_id)
    except Exception:
        _stream_clients.get(camera_id, set()).discard(websocket)
        try:
            from survivalence.ingestion.frame_streamer import _detection_clients
            _detection_clients.get(camera_id, set()).discard(websocket)
        except Exception:
            pass
        logger.info("Stream WebSocket disconnected", camera_id=camera_id)


async def broadcast_alert(alert_data: dict) -> None:
    """Broadcast an alert to all connected WebSocket clients."""
    dead = set()
    for ws in _alert_clients:
        try:
            await ws.send_json(alert_data)
        except Exception:
            dead.add(ws)
    _alert_clients.difference_update(dead)
