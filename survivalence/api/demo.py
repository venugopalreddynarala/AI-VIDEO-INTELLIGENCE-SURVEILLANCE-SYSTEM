"""
Demo data provider for the Survivalence dashboard.

Generates realistic simulated cameras, alerts, metrics, and timeline
data so the dashboard renders fully without real cameras or ML models.
"""

from __future__ import annotations

import random
import time
import uuid
from datetime import datetime, timezone, timedelta


# ── Demo Cameras ──────────────────────────────────────────────

DEMO_CAMERAS = [
    {
        "camera_id": "cam-lobby-01",
        "name": "Main Lobby",
        "fps": 24.8,
        "latency_ms": 12.3,
        "total_detections": 18472,
        "active_tracks": 7,
        "alerts_last_hour": 2,
        "false_alarm_rate": 0.03,
        "uptime_seconds": 86340.0,
        "status": "active",
    },
    {
        "camera_id": "cam-parking-02",
        "name": "Parking Garage B2",
        "fps": 15.1,
        "latency_ms": 18.7,
        "total_detections": 9241,
        "active_tracks": 3,
        "alerts_last_hour": 1,
        "false_alarm_rate": 0.05,
        "uptime_seconds": 86340.0,
        "status": "active",
    },
    {
        "camera_id": "cam-entrance-03",
        "name": "North Entrance",
        "fps": 29.9,
        "latency_ms": 8.1,
        "total_detections": 24105,
        "active_tracks": 12,
        "alerts_last_hour": 0,
        "false_alarm_rate": 0.02,
        "uptime_seconds": 86340.0,
        "status": "active",
    },
    {
        "camera_id": "cam-corridor-04",
        "name": "East Corridor",
        "fps": 20.0,
        "latency_ms": 14.5,
        "total_detections": 12830,
        "active_tracks": 5,
        "alerts_last_hour": 3,
        "false_alarm_rate": 0.04,
        "uptime_seconds": 72100.0,
        "status": "active",
    },
    {
        "camera_id": "cam-perimeter-05",
        "name": "Perimeter Fence West",
        "fps": 0.0,
        "latency_ms": 0.0,
        "total_detections": 6200,
        "active_tracks": 0,
        "alerts_last_hour": 0,
        "false_alarm_rate": 0.01,
        "uptime_seconds": 43200.0,
        "status": "offline",
    },
    {
        "camera_id": "cam-warehouse-06",
        "name": "Warehouse Loading Dock",
        "fps": 14.7,
        "latency_ms": 22.3,
        "total_detections": 7560,
        "active_tracks": 2,
        "alerts_last_hour": 1,
        "false_alarm_rate": 0.06,
        "uptime_seconds": 86340.0,
        "status": "active",
    },
]


# ── Demo Alerts ───────────────────────────────────────────────

_EVENT_TYPES = [
    "loitering", "sudden_running", "aggression",
    "restricted_zone", "abandoned_object",
]
_SEVERITIES = ["low", "medium", "high", "critical"]
_EXPLANATIONS = [
    "Individual remained stationary in monitored zone for 4m 12s, exceeding the 3-minute threshold.",
    "Sudden velocity increase detected (walking → running transition) near restricted area.",
    "Aggressive posture detected between two individuals. Arm extension and rapid movement patterns observed.",
    "Unauthorized entry into restricted zone 'Server Room Perimeter' by unidentified individual.",
    "Unattended bag detected for 2m 30s in high-traffic corridor. No owner within 15m radius.",
    "Group of 3 individuals loitering near emergency exit for extended period.",
    "Person running at high speed through parking garage, potential pursuit scenario.",
    "Repeated pacing behavior detected — possible reconnaissance activity.",
]


def _random_time_ago(max_hours: int = 24) -> str:
    """Generate a random ISO timestamp within the last N hours."""
    delta = timedelta(seconds=random.randint(60, max_hours * 3600))
    dt = datetime.now(timezone.utc) - delta
    return dt.isoformat()


def _generate_alert(index: int) -> dict:
    cam = random.choice(DEMO_CAMERAS[:4])  # only active cameras
    event_type = random.choice(_EVENT_TYPES)
    severity = random.choices(
        _SEVERITIES, weights=[30, 40, 20, 10], k=1
    )[0]
    return {
        "alert_id": str(uuid.uuid4()),
        "event_type": event_type,
        "severity": severity,
        "probability": round(random.uniform(0.55, 0.98), 3),
        "camera_id": cam["camera_id"],
        "involved_track_ids": [random.randint(100, 999) for _ in range(random.randint(1, 3))],
        "start_time": _random_time_ago(24),
        "end_time": None,
        "duration": round(random.uniform(2.0, 300.0), 1),
        "bounding_boxes": [],
        "snapshot_url": None,
        "clip_url": None,
        "explanation": random.choice(_EXPLANATIONS),
        "status": "active",
        "reviewed_by": None,
    }


def get_demo_cameras() -> list:
    """Return simulated camera list."""
    return [dict(c) for c in DEMO_CAMERAS]


def get_demo_alerts(limit: int = 50) -> list:
    """Return simulated alert list."""
    alerts = [_generate_alert(i) for i in range(limit)]
    # Sort by start_time descending (most recent first)
    alerts.sort(key=lambda a: a["start_time"], reverse=True)
    return alerts


def get_demo_alert_stats() -> dict:
    """Return simulated alert statistics."""
    return {
        "active_alerts": 4,
        "total_alerts": 47,
        "critical_count": 3,
        "active_cameras": 5,
        "avg_fps": 20.9,
        "events_by_type": {
            "loitering": 14,
            "sudden_running": 11,
            "restricted_zone": 9,
            "aggression": 7,
            "abandoned_object": 6,
        },
        "events_by_severity": {
            "low": 15,
            "medium": 18,
            "high": 10,
            "critical": 4,
        },
        "false_alarm_count": 3,
        "false_alarm_rate": 0.064,
    }


def get_demo_timeline(hours: int = 24) -> dict:
    """Return simulated event timeline buckets."""
    now = datetime.now(timezone.utc)
    buckets = []
    for h in range(hours, 0, -1):
        t = now - timedelta(hours=h)
        buckets.append({
            "label": t.strftime("%H:%M"),
            "time": t.isoformat(),
            "count": random.randint(0, 12),
        })
    return {"buckets": buckets}


def get_demo_analytics_stats() -> dict:
    """Return simulated analytics distribution."""
    return {
        "by_type": {
            "loitering": 14,
            "sudden_running": 11,
            "restricted_zone": 9,
            "aggression": 7,
            "abandoned_object": 6,
        },
        "by_severity": {
            "low": 15,
            "medium": 18,
            "high": 10,
            "critical": 4,
        },
        "total_events": 47,
        "avg_confidence": 0.78,
    }


def get_demo_heatmap(camera_id: str) -> dict:
    """Return simulated heatmap grid."""
    rows, cols = 20, 32
    grid = []
    # Create a gaussian-like hotspot pattern
    cx, cy = cols // 2 + random.randint(-4, 4), rows // 2 + random.randint(-3, 3)
    for r in range(rows):
        row = []
        for c in range(cols):
            dist = ((r - cy) ** 2 + (c - cx) ** 2) ** 0.5
            val = max(0, 1.0 - dist / 12) + random.uniform(0, 0.15)
            row.append(round(min(val, 1.0), 3))
        grid.append(row)
    return {
        "camera_id": camera_id,
        "grid": grid,
    }
