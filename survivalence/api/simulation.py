"""
Real-time simulation engine for Survivalence demo mode.

Runs as an async background task during the app lifespan.  Generates:
  • Simulated moving tracks per camera (position, velocity, bbox)
  • Periodic behaviour-event alerts broadcast over WebSocket
  • Per-camera state snapshots pushed to stream WebSocket clients

This lets the dashboard show fully-animated, live-updating camera feeds,
real-time alert toasts, and ticking metrics — all without any real
cameras, ML models, Redis or Postgres.
"""

from __future__ import annotations

import asyncio
import math
import random
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from survivalence.core.logging import get_logger

logger = get_logger(__name__)

# ── Constants ─────────────────────────────────────────────────

_EVENT_TYPES = [
    "loitering", "sudden_running", "aggression",
    "restricted_zone", "abandoned_object",
]

_SEVERITIES = ["low", "medium", "high", "critical"]
_SEVERITY_WEIGHTS = [30, 40, 20, 10]

_EXPLANATIONS = {
    "loitering": [
        "Individual remained stationary in monitored zone for {dur}, exceeding the 3-minute threshold.",
        "Subject loitering near restricted doorway — no authorised badge detected.",
        "Group of {n} individuals loitering near emergency exit for extended period.",
    ],
    "sudden_running": [
        "Sudden velocity increase detected (walking → running) at {speed:.1f} m/s near camera.",
        "Person running at high speed through area — potential pursuit scenario.",
        "Rapid movement anomaly: track {tid} accelerated from 1.2 m/s to {speed:.1f} m/s.",
    ],
    "aggression": [
        "Aggressive posture detected between two individuals — arm extension and rapid movement.",
        "Physical altercation indicators: sudden close proximity + high limb velocity between track {tid} and {tid2}.",
        "Threat posture recognised — raised arm trajectory directed at nearby person.",
    ],
    "restricted_zone": [
        "Unauthorised entry into restricted zone 'Server Room Perimeter' by unidentified individual.",
        "Track {tid} crossed restricted boundary polygon at ({x:.0f}, {y:.0f}).",
        "Perimeter breach: subject entered exclusion zone without prior clearance.",
    ],
    "abandoned_object": [
        "Unattended bag detected for {dur} in high-traffic corridor — no owner within 15 m.",
        "Stationary object at ({x:.0f}, {y:.0f}) with no associated track for {dur}.",
        "Abandoned item alert: backpack left at location for over 2 minutes.",
    ],
}

CAMERA_SCENES = {
    "cam-lobby-01": {"label": "Main Lobby", "base_people": 6, "speed": 1.0},
    "cam-parking-02": {"label": "Parking Garage B2", "base_people": 3, "speed": 0.7},
    "cam-entrance-03": {"label": "North Entrance", "base_people": 10, "speed": 1.3},
    "cam-corridor-04": {"label": "East Corridor", "base_people": 4, "speed": 0.9},
    "cam-warehouse-06": {"label": "Warehouse Loading Dock", "base_people": 2, "speed": 0.5},
}

# virtual canvas resolution for simulation (matches 16:9 display)
SIM_W, SIM_H = 640, 360


# ── Track simulation ─────────────────────────────────────────

class SimTrack:
    """A simulated person moving through the camera's field of view."""

    __slots__ = (
        "track_id", "x", "y", "vx", "vy", "w", "h",
        "age", "class_name", "entered", "color_idx",
    )

    def __init__(self, track_id: int):
        self.track_id = track_id
        self.w = random.randint(22, 38)
        self.h = random.randint(50, 75)
        # Spawn from a random edge
        edge = random.choice(["left", "right", "top", "bottom"])
        if edge == "left":
            self.x, self.y = -self.w, random.randint(40, SIM_H - 60)
            self.vx = random.uniform(0.4, 1.2)
            self.vy = random.uniform(-0.3, 0.3)
        elif edge == "right":
            self.x, self.y = SIM_W + self.w, random.randint(40, SIM_H - 60)
            self.vx = -random.uniform(0.4, 1.2)
            self.vy = random.uniform(-0.3, 0.3)
        elif edge == "top":
            self.x, self.y = random.randint(40, SIM_W - 60), -self.h
            self.vx = random.uniform(-0.3, 0.3)
            self.vy = random.uniform(0.4, 1.0)
        else:
            self.x, self.y = random.randint(40, SIM_W - 60), SIM_H + self.h
            self.vx = random.uniform(-0.3, 0.3)
            self.vy = -random.uniform(0.4, 1.0)
        self.age = 0
        self.class_name = random.choices(
            ["person", "person", "person", "vehicle", "bicycle"],
            weights=[70, 70, 70, 15, 5],
        )[0]
        self.entered = time.time()
        self.color_idx = random.randint(0, 5)

    def step(self, dt: float, speed_mult: float = 1.0) -> None:
        self.vx += random.uniform(-0.05, 0.05)
        self.vy += random.uniform(-0.05, 0.05)
        self.x += self.vx * dt * 60 * speed_mult
        self.y += self.vy * dt * 60 * speed_mult
        self.age += 1

    @property
    def is_offscreen(self) -> bool:
        margin = 60
        return (
            self.x < -margin or self.x > SIM_W + margin
            or self.y < -margin or self.y > SIM_H + margin
        )

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "x": round(self.x, 1),
            "y": round(self.y, 1),
            "w": self.w,
            "h": self.h,
            "vx": round(self.vx, 2),
            "vy": round(self.vy, 2),
            "class": self.class_name,
            "age": self.age,
            "color_idx": self.color_idx,
        }


class CameraSimulation:
    """Manages the track pool for a single camera."""

    def __init__(self, camera_id: str, scene: dict):
        self.camera_id = camera_id
        self.scene = scene
        self.tracks: Dict[int, SimTrack] = {}
        self._next_id = 100
        self._frame_idx = 0
        self._detections_total = random.randint(5000, 25000)
        self._start = time.time()

    def tick(self, dt: float) -> dict:
        """Advance one simulation step and return the camera state snapshot."""
        self._frame_idx += 1
        speed = self.scene.get("speed", 1.0)

        # Move existing tracks
        dead = []
        for tid, t in self.tracks.items():
            t.step(dt, speed)
            if t.is_offscreen:
                dead.append(tid)
        for tid in dead:
            del self.tracks[tid]

        # Spawn new tracks to maintain target population
        target = self.scene.get("base_people", 5)
        # Add slight randomness
        target += random.randint(-1, 2)
        while len(self.tracks) < max(target, 1):
            t = SimTrack(self._next_id)
            self.tracks[self._next_id] = t
            self._next_id += 1
            self._detections_total += 1

        base_fps = {"cam-lobby-01": 24.8, "cam-parking-02": 15.1,
                     "cam-entrance-03": 29.9, "cam-corridor-04": 20.0,
                     "cam-warehouse-06": 14.7}.get(self.camera_id, 20.0)

        return {
            "camera_id": self.camera_id,
            "frame_idx": self._frame_idx,
            "timestamp": time.time(),
            "fps": round(base_fps + random.uniform(-0.5, 0.5), 1),
            "latency_ms": round(random.uniform(6, 25), 1),
            "active_tracks": len(self.tracks),
            "total_detections": self._detections_total,
            "tracks": [t.to_dict() for t in self.tracks.values()],
        }


# ── Simulation Engine ─────────────────────────────────────────

class SimulationEngine:
    """Background async engine that drives all camera simulations
    and periodically emits alerts via WebSocket broadcast."""

    def __init__(self) -> None:
        self.cameras: Dict[str, CameraSimulation] = {}
        self.latest_state: Dict[str, dict] = {}  # camera_id → last tick snapshot
        self._task: Optional[asyncio.Task] = None
        self._alert_task: Optional[asyncio.Task] = None
        self._running = False
        self._alert_count = 0
        self._total_alerts = 0

        for cam_id, scene in CAMERA_SCENES.items():
            self.cameras[cam_id] = CameraSimulation(cam_id, scene)

    # -- lifecycle --

    async def start(self) -> None:
        self._running = True
        self._task = asyncio.create_task(self._stream_loop(), name="sim-stream")
        self._alert_task = asyncio.create_task(self._alert_loop(), name="sim-alerts")
        logger.info("Simulation engine started", cameras=len(self.cameras))

    async def stop(self) -> None:
        self._running = False
        for t in (self._task, self._alert_task):
            if t:
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass
        logger.info("Simulation engine stopped")

    # -- camera stream loop (pushes to /ws/stream/{id} clients) --

    async def _stream_loop(self) -> None:
        """Tick every camera at ~10 fps and push state to stream WS clients."""
        from survivalence.api.routers.websocket import _stream_clients

        dt = 1 / 10  # 10 ticks per second
        while self._running:
            for cam_id, sim in self.cameras.items():
                state = sim.tick(dt)
                self.latest_state[cam_id] = state  # store for REST polling
                clients = _stream_clients.get(cam_id, set())
                if clients:
                    dead = set()
                    for ws in clients:
                        try:
                            await ws.send_json(state)
                        except Exception:
                            dead.add(ws)
                    clients.difference_update(dead)
            await asyncio.sleep(dt)

    # -- alert generation loop --

    async def _alert_loop(self) -> None:
        """Generate a random alert every 8-18 seconds and broadcast."""
        from survivalence.api.routers.websocket import broadcast_alert

        # Initial delay so dashboard loads first
        await asyncio.sleep(3)

        while self._running:
            interval = random.uniform(8, 18)
            await asyncio.sleep(interval)
            if not self._running:
                break

            alert = self._generate_alert()
            self._total_alerts += 1
            try:
                await broadcast_alert(alert)
                logger.info(
                    "Sim alert broadcast",
                    event_type=alert["event_type"],
                    camera=alert["camera_id"],
                    severity=alert["severity"],
                )
            except Exception as e:
                logger.warning("Failed to broadcast sim alert", error=str(e))

    def _generate_alert(self) -> dict:
        cam_id = random.choice(list(self.cameras.keys()))
        sim = self.cameras[cam_id]
        event_type = random.choice(_EVENT_TYPES)
        severity = random.choices(_SEVERITIES, weights=_SEVERITY_WEIGHTS, k=1)[0]

        # Pick tracks from the camera for realism
        track_ids = []
        if sim.tracks:
            sample = random.sample(
                list(sim.tracks.keys()),
                min(random.randint(1, 3), len(sim.tracks)),
            )
            track_ids = sample

        # Generate contextual explanation
        templates = _EXPLANATIONS.get(event_type, ["Anomalous behaviour detected."])
        tmpl = random.choice(templates)
        dur_secs = random.randint(30, 300)
        explanation = tmpl.format(
            dur=f"{dur_secs // 60}m {dur_secs % 60}s",
            n=random.randint(2, 5),
            speed=random.uniform(2.5, 6.0),
            tid=track_ids[0] if track_ids else 0,
            tid2=track_ids[1] if len(track_ids) > 1 else track_ids[0] if track_ids else 0,
            x=random.uniform(100, 500),
            y=random.uniform(80, 300),
        )

        return {
            "alert_id": str(uuid.uuid4()),
            "event_type": event_type,
            "severity": severity,
            "probability": round(random.uniform(0.55, 0.98), 3),
            "camera_id": cam_id,
            "involved_track_ids": track_ids,
            "start_time": datetime.now(timezone.utc).isoformat(),
            "end_time": None,
            "duration": round(random.uniform(2.0, 300.0), 1),
            "bounding_boxes": [],
            "snapshot_url": None,
            "clip_url": None,
            "explanation": explanation,
            "status": "active",
            "reviewed_by": None,
        }

    # -- public state for REST endpoints --

    def get_camera_state(self, camera_id: str) -> Optional[dict]:
        sim = self.cameras.get(camera_id)
        if sim:
            return sim.tick(0)  # zero-dt = current snapshot
        return None

    @property
    def alert_total(self) -> int:
        return self._total_alerts
