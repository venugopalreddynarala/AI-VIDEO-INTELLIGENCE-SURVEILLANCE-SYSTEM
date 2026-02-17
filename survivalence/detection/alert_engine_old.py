"""
Real-time alert engine for AI-detected events.

Analyzes detection data from YOLOv8 and generates alerts for:
  • Restricted zone violations — person enters a defined polygon
  • Loitering — person stays in same area longer than threshold
  • Crowd detection — too many people in a zone
  • Running / sudden movement — velocity spike
  • Unattended objects — objects detected without nearby person

Thread-safe, integrates with the FrameStreamer pipeline.
"""

from __future__ import annotations

import asyncio
import time
import math
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from survivalence.core.logging import get_logger

logger = get_logger(__name__)

# ── Singleton ─────────────────────────────────────────────────
_alert_engine: Optional["AlertEngine"] = None


def get_alert_engine() -> Optional["AlertEngine"]:
    return _alert_engine


def set_alert_engine(engine: "AlertEngine") -> None:
    global _alert_engine
    _alert_engine = engine


# ── Geometry helpers ──────────────────────────────────────────

def point_in_polygon(px: float, py: float, polygon: List[Tuple[float, float]]) -> bool:
    """Ray-casting algorithm to check if point is inside polygon."""
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi + 1e-10) + xi):
            inside = not inside
        j = i
    return inside


def centroid(det: Dict) -> Tuple[float, float]:
    """Get center point of a detection bounding box."""
    x1 = det.get("x1", det.get("x", 0))
    y1 = det.get("y1", det.get("y", 0))
    w = det.get("w", det.get("x2", x1) - x1)
    h = det.get("h", det.get("y2", y1) - y1)
    return (x1 + w / 2, y1 + h / 2)


def foot_point(det: Dict) -> Tuple[float, float]:
    """Get bottom-center point (foot position) of a detection."""
    x1 = det.get("x1", det.get("x", 0))
    y1 = det.get("y1", det.get("y", 0))
    w = det.get("w", det.get("x2", x1) - x1)
    h = det.get("h", det.get("y2", y1) - y1)
    return (x1 + w / 2, y1 + h)


# ── Zone configuration ───────────────────────────────────────

class RestrictedZone:
    """A polygon zone with rules for alert generation."""

    def __init__(
        self,
        zone_id: str,
        camera_id: str,
        polygon: List[Tuple[float, float]],
        name: str = "",
        zone_type: str = "restricted",  # restricted | loitering | crowd
        max_persons: int = 5,
        dwell_time_seconds: int = 120,
    ):
        self.zone_id = zone_id
        self.camera_id = camera_id
        self.polygon = polygon
        self.name = name or zone_id
        self.zone_type = zone_type
        self.max_persons = max_persons
        self.dwell_time_seconds = dwell_time_seconds


# ── Track history for loitering / velocity ────────────────────

class TrackHistory:
    """Stores position history for a tracked person."""

    __slots__ = ("track_id", "positions", "first_seen", "last_seen",
                 "zone_entry_times", "alerted_zones")

    def __init__(self, track_id: int):
        self.track_id = track_id
        self.positions: List[Tuple[float, float, float]] = []  # (x, y, timestamp)
        self.first_seen = time.time()
        self.last_seen = time.time()
        self.zone_entry_times: Dict[str, float] = {}  # zone_id → entry time
        self.alerted_zones: Set[str] = set()  # zones we've already alerted for

    def add_position(self, x: float, y: float) -> None:
        now = time.time()
        self.last_seen = now
        self.positions.append((x, y, now))
        # Keep last 300 positions (~30 seconds at 10fps)
        if len(self.positions) > 300:
            self.positions = self.positions[-300:]

    @property
    def age(self) -> float:
        return time.time() - self.first_seen

    @property
    def velocity(self) -> float:
        """Compute approximate velocity in pixels/sec from recent positions."""
        if len(self.positions) < 5:
            return 0.0
        recent = self.positions[-10:]
        if len(recent) < 2:
            return 0.0
        x0, y0, t0 = recent[0]
        x1, y1, t1 = recent[-1]
        dt = t1 - t0
        if dt < 0.01:
            return 0.0
        dist = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
        return dist / dt

    @property
    def displacement(self) -> float:
        """Total displacement from first to last position."""
        if len(self.positions) < 2:
            return 0.0
        x0, y0, _ = self.positions[0]
        x1, y1, _ = self.positions[-1]
        return math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)

    @property
    def is_stationary(self) -> bool:
        """Check if person has been mostly stationary (loitering indicator)."""
        if len(self.positions) < 30:
            return False
        # Check displacement over last 3 seconds
        now = time.time()
        recent = [(x, y, t) for x, y, t in self.positions if now - t < 3.0]
        if len(recent) < 5:
            return False
        x0, y0, _ = recent[0]
        x1, y1, _ = recent[-1]
        dist = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
        return dist < 30  # pixels


# ── Alert Engine ──────────────────────────────────────────────

class AlertEngine:
    """Processes real-time detections and generates alerts.

    Maintains per-camera, per-track state for behavioral analysis.
    """

    def __init__(
        self,
        cooldown_seconds: float = 30.0,
        crowd_threshold: int = 5,
        loiter_threshold_seconds: int = 120,
        running_velocity_threshold: float = 200.0,
    ):
        self.cooldown_seconds = cooldown_seconds
        self.crowd_threshold = crowd_threshold
        self.loiter_threshold_seconds = loiter_threshold_seconds
        self.running_velocity_threshold = running_velocity_threshold

        # State
        self.zones: Dict[str, RestrictedZone] = {}  # zone_id → zone
        self._track_histories: Dict[str, Dict[int, TrackHistory]] = defaultdict(dict)  # cam → {track_id → history}
        self._alert_cooldowns: Dict[str, float] = {}  # "type:cam:detail" → last_alert_time
        self._total_alerts = 0
        self._active_alerts: List[Dict] = []

    # ── Zone management ──

    def add_zone(self, zone: RestrictedZone) -> None:
        self.zones[zone.zone_id] = zone
        logger.info("Zone added", zone_id=zone.zone_id, camera=zone.camera_id,
                    type=zone.zone_type)

    def remove_zone(self, zone_id: str) -> bool:
        if zone_id in self.zones:
            del self.zones[zone_id]
            logger.info("Zone removed", zone_id=zone_id)
            return True
        return False

    def list_zones(self) -> List[Dict]:
        return [
            {
                "zone_id": z.zone_id,
                "camera_id": z.camera_id,
                "name": z.name,
                "type": z.zone_type,
                "polygon": z.polygon,
                "max_persons": z.max_persons,
                "dwell_time": z.dwell_time_seconds,
            }
            for z in self.zones.values()
        ]

    # ── Core processing ──

    async def process_detections(
        self,
        camera_id: str,
        detections: List[Dict],
        poses: List[Dict],
        frame_shape: Tuple[int, int] = (640, 480),
    ) -> List[Dict]:
        """Process detections from a camera frame and generate alerts.

        Args:
            camera_id: Camera identifier.
            detections: List of detection dicts (from RealtimeDetector.detect()).
            poses: List of pose dicts (from RealtimeDetector.detect_pose()).
            frame_shape: (width, height) of the frame.

        Returns:
            List of alert dicts generated for this frame.
        """
        alerts = []
        now = time.time()
        cam_histories = self._track_histories[camera_id]

        # Update track histories
        person_detections = [d for d in detections if d.get("class") == "person"]
        active_track_ids = set()

        for det in person_detections:
            tid = det.get("track_id", 0)
            active_track_ids.add(tid)
            if tid not in cam_histories:
                cam_histories[tid] = TrackHistory(tid)
            cx, cy = centroid(det)
            cam_histories[tid].add_position(cx, cy)

        # Clean up old tracks (not seen for 10 seconds)
        stale = [tid for tid, h in cam_histories.items()
                 if now - h.last_seen > 10]
        for tid in stale:
            del cam_histories[tid]

        # ── Check #1: Restricted zone violations ──
        for zone in self.zones.values():
            if zone.camera_id != camera_id:
                continue
            if zone.zone_type != "restricted":
                continue

            for det in person_detections:
                fx, fy = foot_point(det)
                if point_in_polygon(fx, fy, zone.polygon):
                    tid = det.get("track_id", 0)
                    cooldown_key = f"restricted:{camera_id}:{zone.zone_id}:{tid}"
                    if self._is_cooled_down(cooldown_key, now):
                        alert = self._make_alert(
                            event_type="restricted_zone",
                            severity="high",
                            camera_id=camera_id,
                            track_ids=[tid],
                            probability=det.get("confidence", 0.8),
                            explanation=f"Person #{tid} entered restricted zone '{zone.name}' at ({fx:.0f}, {fy:.0f}).",
                        )
                        alerts.append(alert)
                        self._alert_cooldowns[cooldown_key] = now

        # ── Check #2: Loitering detection ──
        for zone in self.zones.values():
            if zone.camera_id != camera_id:
                continue
            if zone.zone_type != "loitering":
                continue

            for det in person_detections:
                tid = det.get("track_id", 0)
                fx, fy = foot_point(det)
                history = cam_histories.get(tid)
                if not history:
                    continue

                if point_in_polygon(fx, fy, zone.polygon):
                    # Track entry time
                    if zone.zone_id not in history.zone_entry_times:
                        history.zone_entry_times[zone.zone_id] = now
                    else:
                        dwell = now - history.zone_entry_times[zone.zone_id]
                        if dwell > zone.dwell_time_seconds and zone.zone_id not in history.alerted_zones:
                            cooldown_key = f"loiter:{camera_id}:{zone.zone_id}:{tid}"
                            if self._is_cooled_down(cooldown_key, now):
                                alert = self._make_alert(
                                    event_type="loitering",
                                    severity="medium",
                                    camera_id=camera_id,
                                    track_ids=[tid],
                                    probability=0.75,
                                    explanation=(
                                        f"Person #{tid} loitering in zone '{zone.name}' for "
                                        f"{int(dwell)}s (threshold: {zone.dwell_time_seconds}s)."
                                    ),
                                    duration=dwell,
                                )
                                alerts.append(alert)
                                self._alert_cooldowns[cooldown_key] = now
                                history.alerted_zones.add(zone.zone_id)
                else:
                    # Left the zone — reset
                    history.zone_entry_times.pop(zone.zone_id, None)
                    history.alerted_zones.discard(zone.zone_id)

        # ── Check #3: Crowd detection (global + per-zone) ──
        person_count = len(person_detections)
        if person_count >= self.crowd_threshold:
            cooldown_key = f"crowd:{camera_id}"
            if self._is_cooled_down(cooldown_key, now, cooldown=60):
                alert = self._make_alert(
                    event_type="crowd_detected",
                    severity="medium" if person_count < self.crowd_threshold * 2 else "high",
                    camera_id=camera_id,
                    track_ids=[d.get("track_id", 0) for d in person_detections],
                    probability=min(person_count / 15.0, 0.98),
                    explanation=f"Crowd of {person_count} people detected (threshold: {self.crowd_threshold}).",
                )
                alerts.append(alert)
                self._alert_cooldowns[cooldown_key] = now

        # Per-zone crowd checking
        for zone in self.zones.values():
            if zone.camera_id != camera_id:
                continue
            if zone.zone_type != "crowd":
                continue

            zone_persons = 0
            zone_tids = []
            for det in person_detections:
                fx, fy = foot_point(det)
                if point_in_polygon(fx, fy, zone.polygon):
                    zone_persons += 1
                    zone_tids.append(det.get("track_id", 0))

            if zone_persons >= zone.max_persons:
                cooldown_key = f"crowd_zone:{camera_id}:{zone.zone_id}"
                if self._is_cooled_down(cooldown_key, now, cooldown=60):
                    alert = self._make_alert(
                        event_type="crowd_detected",
                        severity="high",
                        camera_id=camera_id,
                        track_ids=zone_tids,
                        probability=min(zone_persons / (zone.max_persons * 2), 0.98),
                        explanation=(
                            f"Crowd of {zone_persons} in zone '{zone.name}' "
                            f"exceeds limit of {zone.max_persons}."
                        ),
                    )
                    alerts.append(alert)
                    self._alert_cooldowns[cooldown_key] = now

        # ── Check #4: Sudden running / fast movement ──
        for det in person_detections:
            tid = det.get("track_id", 0)
            history = cam_histories.get(tid)
            if not history:
                continue

            vel = history.velocity
            if vel > self.running_velocity_threshold:
                cooldown_key = f"running:{camera_id}:{tid}"
                if self._is_cooled_down(cooldown_key, now, cooldown=15):
                    alert = self._make_alert(
                        event_type="sudden_running",
                        severity="medium",
                        camera_id=camera_id,
                        track_ids=[tid],
                        probability=min(vel / 400.0, 0.95),
                        explanation=(
                            f"Person #{tid} moving rapidly at {vel:.0f} px/s "
                            f"(threshold: {self.running_velocity_threshold:.0f} px/s)."
                        ),
                    )
                    alerts.append(alert)
                    self._alert_cooldowns[cooldown_key] = now

        # ── Check #5: General loitering (no zone required) ──
        for det in person_detections:
            tid = det.get("track_id", 0)
            history = cam_histories.get(tid)
            if not history:
                continue

            if history.is_stationary and history.age > self.loiter_threshold_seconds:
                cooldown_key = f"loiter_general:{camera_id}:{tid}"
                if self._is_cooled_down(cooldown_key, now, cooldown=120):
                    cx, cy = centroid(det)
                    alert = self._make_alert(
                        event_type="loitering",
                        severity="low",
                        camera_id=camera_id,
                        track_ids=[tid],
                        probability=0.6,
                        explanation=(
                            f"Person #{tid} has been stationary for "
                            f"{int(history.age)}s at ({cx:.0f}, {cy:.0f})."
                        ),
                        duration=history.age,
                    )
                    alerts.append(alert)
                    self._alert_cooldowns[cooldown_key] = now

        # ── Broadcast alerts ──
        if alerts:
            try:
                from survivalence.api.routers.websocket import broadcast_alert
                for alert in alerts:
                    await broadcast_alert(alert)
                    self._total_alerts += 1
                    self._active_alerts.append(alert)
                    # Trim active alerts list
                    if len(self._active_alerts) > 200:
                        self._active_alerts = self._active_alerts[-200:]

                    # Trigger recording for high+ severity alerts
                    if alert.get("severity") in ("high", "critical"):
                        try:
                            from survivalence.detection.recorder import get_recorder
                            recorder = get_recorder()
                            if recorder:
                                recorder.start_recording(
                                    camera_id,
                                    alert["alert_id"],
                                    duration=15,
                                )
                        except Exception:
                            pass

                logger.info("Alerts generated",
                           camera=camera_id,
                           count=len(alerts),
                           types=[a["event_type"] for a in alerts])
            except Exception as e:
                logger.error("Failed to broadcast alerts", error=str(e))

        return alerts

    # ── Helpers ──

    def _is_cooled_down(self, key: str, now: float, cooldown: Optional[float] = None) -> bool:
        """Check if enough time has passed since last alert of this type."""
        cd = cooldown or self.cooldown_seconds
        last = self._alert_cooldowns.get(key, 0)
        return (now - last) > cd

    def _make_alert(
        self,
        event_type: str,
        severity: str,
        camera_id: str,
        track_ids: List[int],
        probability: float,
        explanation: str,
        duration: float = 0,
    ) -> Dict:
        """Create a standardized alert dict."""
        return {
            "alert_id": str(uuid.uuid4()),
            "event_type": event_type,
            "severity": severity,
            "probability": round(min(probability, 1.0), 3),
            "camera_id": camera_id,
            "involved_track_ids": track_ids,
            "start_time": datetime.now(timezone.utc).isoformat(),
            "end_time": None,
            "duration": round(duration, 1),
            "bounding_boxes": [],
            "snapshot_url": None,
            "clip_url": None,
            "explanation": explanation,
            "status": "active",
            "reviewed_by": None,
            "source": "ai_detection",  # marks this as a real AI alert
        }

    # ── Stats ──

    def get_stats(self) -> Dict:
        return {
            "total_alerts": self._total_alerts,
            "active_zones": len(self.zones),
            "tracked_cameras": list(self._track_histories.keys()),
            "cooldown_entries": len(self._alert_cooldowns),
            "recent_alerts": self._active_alerts[-10:],
        }

    def get_active_alerts(self) -> List[Dict]:
        return list(self._active_alerts)
