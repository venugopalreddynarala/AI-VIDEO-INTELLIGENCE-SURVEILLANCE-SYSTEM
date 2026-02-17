"""
Real-time alert engine for AI-detected events.

Analyzes detection data from YOLOv8 and generates alerts for:
  - Restricted zone violations
  - Loitering detection (zone-based + general)
  - Crowd detection (global + per-zone)
  - Running / sudden movement
  - Fall detection (aspect ratio + pose analysis)
  - Fight / aggression (proximity + velocity)
  - Weapon / dangerous object detection
  - Anomalous / erratic movement
  - Camera tampering (sudden detection drop)
  - Sudden intrusion (detection spike)

Supports:
  - Camera lobbies for grouped monitoring
  - Per-camera alert filtering
  - Alarm system (sound + visual for dangerous events)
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


# ── Alarm levels ─────────────────────────────────────────────
ALARM_LEVELS = {
    "critical": {"sound": True, "visual": "red_flash", "priority": 4, "auto_record": True, "record_duration": 30},
    "high":     {"sound": True, "visual": "orange_pulse", "priority": 3, "auto_record": True, "record_duration": 20},
    "medium":   {"sound": False, "visual": "yellow_steady", "priority": 2, "auto_record": False, "record_duration": 15},
    "low":      {"sound": False, "visual": "blue_dot", "priority": 1, "auto_record": False, "record_duration": 10},
}

DANGEROUS_EVENTS = {"fight_detected", "weapon_detected", "fall_detected", "restricted_zone", "camera_tamper", "aggressive_behavior", "threatening_behavior"}


# ── Geometry helpers ──────────────────────────────────────────

def point_in_polygon(px: float, py: float, polygon: List[Tuple[float, float]]) -> bool:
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
    x1 = det.get("x1", det.get("x", 0))
    y1 = det.get("y1", det.get("y", 0))
    w = det.get("w", det.get("x2", x1) - x1)
    h = det.get("h", det.get("y2", y1) - y1)
    return (x1 + w / 2, y1 + h / 2)


def foot_point(det: Dict) -> Tuple[float, float]:
    x1 = det.get("x1", det.get("x", 0))
    y1 = det.get("y1", det.get("y", 0))
    w = det.get("w", det.get("x2", x1) - x1)
    h = det.get("h", det.get("y2", y1) - y1)
    return (x1 + w / 2, y1 + h)


def bbox_aspect_ratio(det: Dict) -> float:
    w = det.get("w", det.get("x2", 0) - det.get("x1", det.get("x", 0)))
    h = det.get("h", det.get("y2", 0) - det.get("y1", det.get("y", 0)))
    return w / max(h, 1)


def distance_between(det_a: Dict, det_b: Dict) -> float:
    cx_a, cy_a = centroid(det_a)
    cx_b, cy_b = centroid(det_b)
    return math.sqrt((cx_a - cx_b) ** 2 + (cy_a - cy_b) ** 2)


# ── Zone configuration ───────────────────────────────────────

class RestrictedZone:
    def __init__(self, zone_id: str, camera_id: str,
                 polygon: List[Tuple[float, float]], name: str = "",
                 zone_type: str = "restricted", max_persons: int = 5,
                 dwell_time_seconds: int = 120):
        self.zone_id = zone_id
        self.camera_id = camera_id
        self.polygon = polygon
        self.name = name or zone_id
        self.zone_type = zone_type
        self.max_persons = max_persons
        self.dwell_time_seconds = dwell_time_seconds


# ── Camera Lobby ──────────────────────────────────────────────

class CameraLobby:
    def __init__(self, lobby_id: str, name: str, camera_ids: List[str], description: str = ""):
        self.lobby_id = lobby_id
        self.name = name
        self.camera_ids = list(camera_ids)
        self.description = description
        self.created_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> Dict:
        return {
            "lobby_id": self.lobby_id,
            "name": self.name,
            "camera_ids": self.camera_ids,
            "description": self.description,
            "created_at": self.created_at,
        }


# ── Track history ─────────────────────────────────────────────

class TrackHistory:
    __slots__ = ("track_id", "positions", "first_seen", "last_seen",
                 "zone_entry_times", "alerted_zones", "aspect_ratios",
                 "direction_changes", "last_direction")

    def __init__(self, track_id: int):
        self.track_id = track_id
        self.positions: List[Tuple[float, float, float]] = []
        self.first_seen = time.time()
        self.last_seen = time.time()
        self.zone_entry_times: Dict[str, float] = {}
        self.alerted_zones: Set[str] = set()
        self.aspect_ratios: List[Tuple[float, float]] = []
        self.direction_changes: int = 0
        self.last_direction: Optional[Tuple[float, float]] = None

    def add_position(self, x: float, y: float, aspect_ratio: float = 0.0) -> None:
        now = time.time()
        self.last_seen = now
        self.positions.append((x, y, now))
        if len(self.positions) > 300:
            self.positions = self.positions[-300:]
        if aspect_ratio > 0:
            self.aspect_ratios.append((aspect_ratio, now))
            if len(self.aspect_ratios) > 100:
                self.aspect_ratios = self.aspect_ratios[-100:]
        if len(self.positions) >= 3:
            p_prev = self.positions[-3]
            p_curr = self.positions[-1]
            dx = p_curr[0] - p_prev[0]
            dy = p_curr[1] - p_prev[1]
            mag = math.sqrt(dx * dx + dy * dy)
            if mag > 5:
                new_dir = (dx / mag, dy / mag)
                if self.last_direction is not None:
                    dot = new_dir[0] * self.last_direction[0] + new_dir[1] * self.last_direction[1]
                    if dot < -0.5:
                        self.direction_changes += 1
                self.last_direction = new_dir

    @property
    def age(self) -> float:
        return time.time() - self.first_seen

    @property
    def velocity(self) -> float:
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
        return math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2) / dt

    @property
    def displacement(self) -> float:
        if len(self.positions) < 2:
            return 0.0
        x0, y0, _ = self.positions[0]
        x1, y1, _ = self.positions[-1]
        return math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)

    @property
    def is_stationary(self) -> bool:
        if len(self.positions) < 30:
            return False
        now = time.time()
        recent = [(x, y, t) for x, y, t in self.positions if now - t < 3.0]
        if len(recent) < 5:
            return False
        x0, y0, _ = recent[0]
        x1, y1, _ = recent[-1]
        return math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2) < 30

    @property
    def is_erratic(self) -> bool:
        return self.direction_changes > 6 and self.age < 15

    @property
    def aspect_ratio_change(self) -> float:
        if len(self.aspect_ratios) < 5:
            return 0.0
        now = time.time()
        recent = [(r, t) for r, t in self.aspect_ratios if now - t < 2.0]
        older = [(r, t) for r, t in self.aspect_ratios if 2.0 <= now - t < 5.0]
        if not recent or not older:
            return 0.0
        avg_recent = sum(r for r, _ in recent) / len(recent)
        avg_older = sum(r for r, _ in older) / len(older)
        return avg_recent - avg_older


# ── Motion Tracker ────────────────────────────────────────────

class MotionTracker:
    def __init__(self):
        self._frame_motion: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
        self._last_count: Dict[str, int] = {}

    def update(self, camera_id: str, count: int) -> None:
        now = time.time()
        self._frame_motion[camera_id].append((count, now))
        cutoff = now - 60
        self._frame_motion[camera_id] = [
            (c, t) for c, t in self._frame_motion[camera_id] if t > cutoff
        ]
        self._last_count[camera_id] = count

    def sudden_increase(self, camera_id: str, threshold: float = 3.0) -> bool:
        entries = self._frame_motion.get(camera_id, [])
        if len(entries) < 10:
            return False
        recent = [c for c, _ in entries[-5:]]
        older = [c for c, _ in entries[-20:-5]]
        if not older:
            return False
        return (sum(recent) / len(recent)) > (sum(older) / len(older)) + threshold

    def sudden_drop(self, camera_id: str) -> bool:
        entries = self._frame_motion.get(camera_id, [])
        if len(entries) < 15:
            return False
        older = [c for c, _ in entries[-15:-5]]
        recent = [c for c, _ in entries[-5:]]
        avg_older = sum(older) / len(older) if older else 0
        avg_recent = sum(recent) / len(recent) if recent else 0
        return avg_older > 2 and avg_recent < 0.5

    def get_motion_level(self, camera_id: str) -> float:
        now = time.time()
        entries = [(c, t) for c, t in self._frame_motion.get(camera_id, []) if now - t < 10]
        if not entries:
            return 0.0
        return sum(c for c, _ in entries) / len(entries)


# ── Alert Engine ──────────────────────────────────────────────

class AlertEngine:
    def __init__(
        self,
        cooldown_seconds: float = 30.0,
        crowd_threshold: int = 5,
        loiter_threshold_seconds: int = 120,
        running_velocity_threshold: float = 200.0,
        fight_proximity_threshold: float = 60.0,
        fall_aspect_ratio_threshold: float = 0.6,
    ):
        self.cooldown_seconds = cooldown_seconds
        self.crowd_threshold = crowd_threshold
        self.loiter_threshold_seconds = loiter_threshold_seconds
        self.running_velocity_threshold = running_velocity_threshold
        self.fight_proximity_threshold = fight_proximity_threshold
        self.fall_aspect_ratio_threshold = fall_aspect_ratio_threshold

        self.zones: Dict[str, RestrictedZone] = {}
        self.lobbies: Dict[str, CameraLobby] = {}
        self._track_histories: Dict[str, Dict[int, TrackHistory]] = defaultdict(dict)
        self._alert_cooldowns: Dict[str, float] = {}
        self._total_alerts = 0
        self._active_alerts: List[Dict] = []
        self._alarms: List[Dict] = []
        self._motion_tracker = MotionTracker()
        self._dangerous_objects = {"knife", "scissors", "baseball bat", "gun"}

    # ── Lobby management ──

    def add_lobby(self, lobby: CameraLobby) -> None:
        self.lobbies[lobby.lobby_id] = lobby
        logger.info("Lobby added", lobby_id=lobby.lobby_id, cameras=lobby.camera_ids)

    def remove_lobby(self, lobby_id: str) -> bool:
        if lobby_id in self.lobbies:
            del self.lobbies[lobby_id]
            return True
        return False

    def update_lobby(self, lobby_id: str, camera_ids: Optional[List[str]] = None,
                     name: Optional[str] = None) -> bool:
        lobby = self.lobbies.get(lobby_id)
        if not lobby:
            return False
        if camera_ids is not None:
            lobby.camera_ids = list(camera_ids)
        if name is not None:
            lobby.name = name
        return True

    def list_lobbies(self) -> List[Dict]:
        return [l.to_dict() for l in self.lobbies.values()]

    def get_cameras_in_lobby(self, lobby_id: str) -> List[str]:
        lobby = self.lobbies.get(lobby_id)
        return lobby.camera_ids if lobby else []

    # ── Zone management ──

    def add_zone(self, zone: RestrictedZone) -> None:
        self.zones[zone.zone_id] = zone
        logger.info("Zone added", zone_id=zone.zone_id, camera=zone.camera_id, type=zone.zone_type)

    def remove_zone(self, zone_id: str) -> bool:
        if zone_id in self.zones:
            del self.zones[zone_id]
            return True
        return False

    def list_zones(self) -> List[Dict]:
        return [
            {"zone_id": z.zone_id, "camera_id": z.camera_id, "name": z.name,
             "type": z.zone_type, "polygon": z.polygon,
             "max_persons": z.max_persons, "dwell_time": z.dwell_time_seconds}
            for z in self.zones.values()
        ]

    # ── Alert filtering ──

    def get_alerts_by_camera(self, camera_id: str, limit: int = 50) -> List[Dict]:
        return [a for a in self._active_alerts if a.get("camera_id") == camera_id][-limit:]

    def get_alerts_by_cameras(self, camera_ids: List[str], limit: int = 50) -> List[Dict]:
        cam_set = set(camera_ids)
        return [a for a in self._active_alerts if a.get("camera_id") in cam_set][-limit:]

    def get_alerts_by_lobby(self, lobby_id: str, limit: int = 50) -> List[Dict]:
        return self.get_alerts_by_cameras(self.get_cameras_in_lobby(lobby_id), limit)

    def get_alerts_by_severity(self, severity: str, limit: int = 50) -> List[Dict]:
        return [a for a in self._active_alerts if a.get("severity") == severity][-limit:]

    def get_alarm_alerts(self, limit: int = 50) -> List[Dict]:
        return self._alarms[-limit:]

    # ── Core processing ──

    async def process_detections(
        self, camera_id: str, detections: List[Dict],
        poses: List[Dict], frame_shape: Tuple[int, int] = (640, 480),
        emotions: Optional[List[Dict]] = None,
        intents: Optional[List[Dict]] = None,
    ) -> List[Dict]:
        alerts: List[Dict] = []
        now = time.time()
        cam_histories = self._track_histories[camera_id]

        person_dets = [d for d in detections if d.get("class") == "person"]
        non_person_dets = [d for d in detections if d.get("class") != "person"]

        self._motion_tracker.update(camera_id, len(person_dets))

        # Update track histories
        for det in person_dets:
            tid = det.get("track_id", 0)
            if tid not in cam_histories:
                cam_histories[tid] = TrackHistory(tid)
            cx, cy = centroid(det)
            cam_histories[tid].add_position(cx, cy, aspect_ratio=bbox_aspect_ratio(det))

        stale = [tid for tid, h in cam_histories.items() if now - h.last_seen > 10]
        for tid in stale:
            del cam_histories[tid]

        # ── #1: Restricted zone violations ──
        for zone in self.zones.values():
            if zone.camera_id != camera_id or zone.zone_type != "restricted":
                continue
            for det in person_dets:
                fx, fy = foot_point(det)
                if point_in_polygon(fx, fy, zone.polygon):
                    tid = det.get("track_id", 0)
                    ck = f"restricted:{camera_id}:{zone.zone_id}:{tid}"
                    if self._is_cooled_down(ck, now):
                        alerts.append(self._make_alert(
                            "restricted_zone", "high", camera_id, [tid],
                            det.get("confidence", 0.8),
                            f"INTRUSION: Person #{tid} entered restricted zone '{zone.name}' at ({fx:.0f},{fy:.0f}). Immediate attention required.",
                            alarm=True,
                        ))
                        self._alert_cooldowns[ck] = now

        # ── #2: Loitering (zone-based) ──
        for zone in self.zones.values():
            if zone.camera_id != camera_id or zone.zone_type != "loitering":
                continue
            for det in person_dets:
                tid = det.get("track_id", 0)
                hist = cam_histories.get(tid)
                if not hist:
                    continue
                fx, fy = foot_point(det)
                if point_in_polygon(fx, fy, zone.polygon):
                    if zone.zone_id not in hist.zone_entry_times:
                        hist.zone_entry_times[zone.zone_id] = now
                    else:
                        dwell = now - hist.zone_entry_times[zone.zone_id]
                        if dwell > zone.dwell_time_seconds and zone.zone_id not in hist.alerted_zones:
                            ck = f"loiter:{camera_id}:{zone.zone_id}:{tid}"
                            if self._is_cooled_down(ck, now):
                                sev = "high" if dwell > zone.dwell_time_seconds * 2 else "medium"
                                alerts.append(self._make_alert(
                                    "loitering", sev, camera_id, [tid],
                                    min(dwell / (zone.dwell_time_seconds * 3), 0.95),
                                    f"Person #{tid} loitering in zone '{zone.name}' for {int(dwell)}s (threshold: {zone.dwell_time_seconds}s).",
                                    duration=dwell, alarm=sev == "high",
                                ))
                                self._alert_cooldowns[ck] = now
                                hist.alerted_zones.add(zone.zone_id)
                else:
                    hist.zone_entry_times.pop(zone.zone_id, None)
                    hist.alerted_zones.discard(zone.zone_id)

        # ── #3: Crowd detection ──
        pc = len(person_dets)
        if pc >= self.crowd_threshold:
            ck = f"crowd:{camera_id}"
            if self._is_cooled_down(ck, now, cooldown=60):
                sev = "critical" if pc >= self.crowd_threshold * 3 else "high" if pc >= self.crowd_threshold * 2 else "medium"
                alerts.append(self._make_alert(
                    "crowd_detected", sev, camera_id,
                    [d.get("track_id", 0) for d in person_dets],
                    min(pc / 15.0, 0.98),
                    f"Crowd of {pc} people detected (threshold: {self.crowd_threshold}). Potential safety hazard.",
                    alarm=sev in ("high", "critical"),
                ))
                self._alert_cooldowns[ck] = now

        for zone in self.zones.values():
            if zone.camera_id != camera_id or zone.zone_type != "crowd":
                continue
            zp, zt = 0, []
            for det in person_dets:
                if point_in_polygon(*foot_point(det), zone.polygon):
                    zp += 1
                    zt.append(det.get("track_id", 0))
            if zp >= zone.max_persons:
                ck = f"crowd_zone:{camera_id}:{zone.zone_id}"
                if self._is_cooled_down(ck, now, cooldown=60):
                    alerts.append(self._make_alert(
                        "crowd_detected", "high", camera_id, zt,
                        min(zp / (zone.max_persons * 2), 0.98),
                        f"Crowd of {zp} in zone '{zone.name}' exceeds limit of {zone.max_persons}.",
                        alarm=True,
                    ))
                    self._alert_cooldowns[ck] = now

        # ── #4: Sudden running ──
        for det in person_dets:
            tid = det.get("track_id", 0)
            hist = cam_histories.get(tid)
            if not hist:
                continue
            vel = hist.velocity
            if vel > self.running_velocity_threshold:
                ck = f"running:{camera_id}:{tid}"
                if self._is_cooled_down(ck, now, cooldown=15):
                    sev = "high" if vel > self.running_velocity_threshold * 1.5 else "medium"
                    alerts.append(self._make_alert(
                        "sudden_running", sev, camera_id, [tid],
                        min(vel / 400.0, 0.95),
                        f"Person #{tid} moving at {vel:.0f}px/s (threshold: {self.running_velocity_threshold:.0f}px/s). Possible emergency.",
                        alarm=sev == "high",
                    ))
                    self._alert_cooldowns[ck] = now

        # ── #5: General loitering ──
        for det in person_dets:
            tid = det.get("track_id", 0)
            hist = cam_histories.get(tid)
            if hist and hist.is_stationary and hist.age > self.loiter_threshold_seconds:
                ck = f"loiter_general:{camera_id}:{tid}"
                if self._is_cooled_down(ck, now, cooldown=120):
                    cx, cy = centroid(det)
                    alerts.append(self._make_alert(
                        "loitering", "low", camera_id, [tid], 0.6,
                        f"Person #{tid} stationary for {int(hist.age)}s at ({cx:.0f},{cy:.0f}). Possible loitering.",
                        duration=hist.age,
                    ))
                    self._alert_cooldowns[ck] = now

        # ── #6: Fall detection ──
        for det in person_dets:
            tid = det.get("track_id", 0)
            hist = cam_histories.get(tid)
            if not hist:
                continue
            ar_change = hist.aspect_ratio_change
            cur_ar = bbox_aspect_ratio(det)
            if ar_change > self.fall_aspect_ratio_threshold and cur_ar > 1.0:
                ck = f"fall:{camera_id}:{tid}"
                if self._is_cooled_down(ck, now, cooldown=30):
                    pose_ok = self._check_fall_pose(poses, det)
                    prob = 0.85 if pose_ok else 0.65
                    alerts.append(self._make_alert(
                        "fall_detected", "critical", camera_id, [tid], prob,
                        f"FALL DETECTED: Person #{tid} AR changed +{ar_change:.2f} (now {cur_ar:.2f}). "
                        f"{'Pose confirms horizontal. ' if pose_ok else ''}Medical attention may be needed.",
                        alarm=True,
                    ))
                    self._alert_cooldowns[ck] = now

        # ── #7: Fight detection ──
        if len(person_dets) >= 2:
            for i in range(len(person_dets)):
                for j in range(i + 1, len(person_dets)):
                    dist = distance_between(person_dets[i], person_dets[j])
                    if dist < self.fight_proximity_threshold:
                        ti = person_dets[i].get("track_id", 0)
                        tj = person_dets[j].get("track_id", 0)
                        hi, hj = cam_histories.get(ti), cam_histories.get(tj)
                        if hi and hj and hi.velocity > 80 and hj.velocity > 80:
                            cv = hi.velocity + hj.velocity
                            ck = f"fight:{camera_id}:{min(ti, tj)}:{max(ti, tj)}"
                            if self._is_cooled_down(ck, now, cooldown=20):
                                alerts.append(self._make_alert(
                                    "fight_detected", "critical", camera_id, [ti, tj],
                                    min(cv / 500.0, 0.92),
                                    f"FIGHT ALERT: Persons #{ti} and #{tj} in close proximity ({dist:.0f}px) "
                                    f"with aggressive movement ({cv:.0f}px/s). Security intervention needed.",
                                    alarm=True,
                                ))
                                self._alert_cooldowns[ck] = now

        # ── #8: Dangerous objects ──
        for det in non_person_dets:
            cls = det.get("class", "").lower()
            if cls in self._dangerous_objects:
                ck = f"weapon:{camera_id}:{cls}"
                if self._is_cooled_down(ck, now, cooldown=30):
                    conf = det.get("confidence", 0.5)
                    alerts.append(self._make_alert(
                        "weapon_detected", "critical", camera_id,
                        [det.get("track_id", 0)], conf,
                        f"DANGER: {cls.upper()} detected ({conf:.0%} confidence). Immediate investigation required.",
                        alarm=True,
                    ))
                    self._alert_cooldowns[ck] = now

        # ── #9: Erratic movement ──
        for det in person_dets:
            tid = det.get("track_id", 0)
            hist = cam_histories.get(tid)
            if hist and hist.is_erratic:
                ck = f"erratic:{camera_id}:{tid}"
                if self._is_cooled_down(ck, now, cooldown=30):
                    alerts.append(self._make_alert(
                        "anomalous_motion", "medium", camera_id, [tid],
                        min(hist.direction_changes / 12.0, 0.85),
                        f"Person #{tid} erratic movement — {hist.direction_changes} direction reversals in {hist.age:.0f}s. Suspicious behavior.",
                    ))
                    self._alert_cooldowns[ck] = now

        # ── #10: Camera tamper ──
        if self._motion_tracker.sudden_drop(camera_id):
            ck = f"tamper:{camera_id}"
            if self._is_cooled_down(ck, now, cooldown=60):
                alerts.append(self._make_alert(
                    "camera_tamper", "critical", camera_id, [], 0.8,
                    f"CAMERA TAMPER: Sudden loss of detections on {camera_id}. Check camera integrity.",
                    alarm=True,
                ))
                self._alert_cooldowns[ck] = now

        # ── #11: Sudden intrusion ──
        if self._motion_tracker.sudden_increase(camera_id):
            ck = f"intrusion:{camera_id}"
            if self._is_cooled_down(ck, now, cooldown=45):
                lvl = self._motion_tracker.get_motion_level(camera_id)
                alerts.append(self._make_alert(
                    "sudden_intrusion", "high", camera_id,
                    [d.get("track_id", 0) for d in person_dets],
                    min(lvl / 10.0, 0.9),
                    f"Sudden activity increase on {camera_id}. Motion level: {lvl:.1f}. Possible unauthorized entry.",
                    alarm=True,
                ))
                self._alert_cooldowns[ck] = now

        # ── #12: Aggressive behavior (emotion-based) ──
        if emotions:
            for emo in (emotions or []):
                tid = emo.get("track_id", 0)
                emotion = emo.get("emotion", "neutral")
                emo_conf = emo.get("confidence", 0)
                behavior = emo.get("behavior", "normal")
                streak = emo.get("alert_streak", 0)

                if emotion == "angry" and streak >= 4 and emo_conf > 0.45:
                    ck = f"aggressive:{camera_id}:{tid}"
                    if self._is_cooled_down(ck, now, cooldown=30):
                        sev = "critical" if streak >= 8 else "high"
                        alerts.append(self._make_alert(
                            "aggressive_behavior", sev, camera_id, [tid],
                            min(emo_conf, 0.95),
                            f"AGGRESSIVE BEHAVIOR: Person #{tid} showing sustained anger "
                            f"({emo_conf:.0%} confidence, {streak} consecutive frames). "
                            f"Potential threat — monitor closely or dispatch security.",
                            alarm=True,
                        ))
                        self._alert_cooldowns[ck] = now

        # ── #13: Distress detection (emotion-based) ──
        if emotions:
            for emo in (emotions or []):
                tid = emo.get("track_id", 0)
                emotion = emo.get("emotion", "neutral")
                emo_conf = emo.get("confidence", 0)
                streak = emo.get("alert_streak", 0)

                if emotion in ("fear", "sad") and streak >= 5 and emo_conf > 0.40:
                    ck = f"distress:{camera_id}:{tid}"
                    if self._is_cooled_down(ck, now, cooldown=45):
                        label = "FEAR" if emotion == "fear" else "DISTRESS"
                        sev = "high" if emotion == "fear" else "medium"
                        alerts.append(self._make_alert(
                            "distress_detected", sev, camera_id, [tid],
                            min(emo_conf, 0.90),
                            f"{label} DETECTED: Person #{tid} showing sustained {emotion} "
                            f"({emo_conf:.0%} confidence, {streak} frames). "
                            f"May require welfare check or assistance.",
                            alarm=emotion == "fear",
                        ))
                        self._alert_cooldowns[ck] = now

        # ── #14: Threatening behavior (intent-based) ──
        if intents:
            for intent_data in intents:
                tid = intent_data.get("track_id", 0)
                intent = intent_data.get("intent", "calm")
                score = intent_data.get("intent_score", 0)
                prediction = intent_data.get("prediction", "")

                if intent == "threatening" and score > 0.65:
                    ck = f"threatening:{camera_id}:{tid}"
                    if self._is_cooled_down(ck, now, cooldown=25):
                        alerts.append(self._make_alert(
                            "threatening_behavior", "critical", camera_id, [tid],
                            min(score, 0.95),
                            f"THREATENING BEHAVIOR: Person #{tid} exhibiting hostile intent "
                            f"(score: {score:.0%}). Prediction: {prediction}. "
                            f"Immediate security response recommended.",
                            alarm=True,
                        ))
                        self._alert_cooldowns[ck] = now

                elif intent == "agitated" and score > 0.50:
                    ck = f"agitated:{camera_id}:{tid}"
                    if self._is_cooled_down(ck, now, cooldown=40):
                        alerts.append(self._make_alert(
                            "escalating_intent", "high", camera_id, [tid],
                            min(score, 0.85),
                            f"ESCALATING BEHAVIOR: Person #{tid} showing agitated intent "
                            f"(score: {score:.0%}). Prediction: {prediction}. "
                            f"Monitor closely — may escalate further.",
                            alarm=False,
                        ))
                        self._alert_cooldowns[ck] = now

        # ── Broadcast ──
        if alerts:
            try:
                from survivalence.api.routers.websocket import broadcast_alert
                for alert in alerts:
                    await broadcast_alert(alert)
                    self._total_alerts += 1
                    self._active_alerts.append(alert)
                    if len(self._active_alerts) > 500:
                        self._active_alerts = self._active_alerts[-500:]
                    if alert.get("alarm"):
                        self._alarms.append(alert)
                        if len(self._alarms) > 200:
                            self._alarms = self._alarms[-200:]
                    acfg = ALARM_LEVELS.get(alert.get("severity", "low"), {})
                    if acfg.get("auto_record") or alert.get("alarm"):
                        try:
                            from survivalence.detection.recorder import get_recorder
                            rec = get_recorder()
                            if rec:
                                rec.start_recording(camera_id, alert["alert_id"],
                                                    duration=acfg.get("record_duration", 15))
                        except Exception:
                            pass
                logger.info("Alerts generated", camera=camera_id, count=len(alerts),
                           types=[a["event_type"] for a in alerts],
                           alarms=sum(1 for a in alerts if a.get("alarm")))
            except Exception as e:
                logger.error("Failed to broadcast alerts", error=str(e))

        return alerts

    def _check_fall_pose(self, poses: List[Dict], det: Dict) -> bool:
        if not poses:
            return False
        cx, cy = centroid(det)
        best_d, best_p = float('inf'), None
        for p in poses:
            pcx = (p.get("x1", 0) + p.get("x2", 0)) / 2
            pcy = (p.get("y1", 0) + p.get("y2", 0)) / 2
            d = math.sqrt((cx - pcx) ** 2 + (cy - pcy) ** 2)
            if d < best_d:
                best_d, best_p = d, p
        if not best_p or best_d > 100:
            return False
        kps = best_p.get("keypoints", [])
        if len(kps) < 13:
            return False
        ls, lh = kps[5], kps[11]
        if ls[2] > 0.3 and lh[2] > 0.3:
            return abs(ls[0] - lh[0]) > abs(ls[1] - lh[1]) * 0.8
        return False

    def _is_cooled_down(self, key: str, now: float, cooldown: Optional[float] = None) -> bool:
        cd = cooldown or self.cooldown_seconds
        return (now - self._alert_cooldowns.get(key, 0)) > cd

    def _make_alert(self, event_type: str, severity: str, camera_id: str,
                    track_ids: List[int], probability: float, explanation: str,
                    duration: float = 0, alarm: bool = False) -> Dict:
        if event_type in DANGEROUS_EVENTS and severity not in ("high", "critical"):
            severity = "high"
            alarm = True
        acfg = ALARM_LEVELS.get(severity, ALARM_LEVELS["low"])
        is_alarm = alarm or event_type in DANGEROUS_EVENTS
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
            "source": "ai_detection",
            "alarm": is_alarm,
            "alarm_sound": acfg.get("sound", False) if is_alarm else False,
            "alarm_visual": acfg.get("visual", "none") if is_alarm else "none",
            "alarm_priority": acfg.get("priority", 1),
        }

    # ── Stats ──

    def get_stats(self) -> Dict:
        return {
            "total_alerts": self._total_alerts,
            "active_zones": len(self.zones),
            "active_lobbies": len(self.lobbies),
            "tracked_cameras": list(self._track_histories.keys()),
            "cooldown_entries": len(self._alert_cooldowns),
            "alarm_count": len(self._alarms),
            "motion_levels": {
                cam: round(self._motion_tracker.get_motion_level(cam), 2)
                for cam in self._track_histories.keys()
            },
            "recent_alerts": self._active_alerts[-10:],
        }

    def get_active_alerts(self) -> List[Dict]:
        return list(self._active_alerts)

