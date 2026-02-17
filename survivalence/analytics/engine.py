"""
Analytics Engine - statistics, heatmaps, dwell time analysis.

Design Decision:
    The analytics engine maintains in-memory accumulators for fast updates
    on every frame, then periodically flushes aggregates to the database.
    Heatmaps use a low-resolution grid (e.g., 64x48) that accumulates
    centroid positions of all tracked persons, providing spatial density
    visualization without storing per-pixel data.
"""

from __future__ import annotations

import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np

from survivalence.core.config import AnalyticsConfig
from survivalence.core.logging import get_logger
from survivalence.core.models import EventType, FramePacket

logger = get_logger(__name__)


class CameraAnalytics:
    """Per-camera analytics accumulator."""

    def __init__(self, camera_id: str, heatmap_resolution: Tuple[int, int]) -> None:
        self.camera_id = camera_id
        self.heatmap_resolution = heatmap_resolution

        # Heatmap: low-res grid of occupancy counts
        self.heatmap = np.zeros(
            (heatmap_resolution[1], heatmap_resolution[0]), dtype=np.float64
        )

        # Event counters
        self.event_counts: Dict[str, int] = defaultdict(int)
        self.false_alarm_count: int = 0
        self.total_detections: int = 0
        self.total_frames: int = 0

        # Dwell time tracking
        self.dwell_times: List[float] = []
        self._track_first_seen: Dict[int, float] = {}
        self._track_last_seen: Dict[int, float] = {}

        # Time tracking
        self.start_time = time.time()
        self.last_flush_time = time.time()

    def update(self, packet: FramePacket) -> None:
        """Update analytics with a new frame packet."""
        self.total_frames += 1
        self.total_detections += len(packet.detections)

        # Update heatmap from track positions
        if packet.resolution[0] > 0 and packet.resolution[1] > 0:
            scale_x = self.heatmap_resolution[0] / packet.resolution[0]
            scale_y = self.heatmap_resolution[1] / packet.resolution[1]

            for track in packet.tracks:
                if track.class_name == "person":
                    cx, cy = track.bbox.center
                    gx = int(cx * scale_x)
                    gy = int(cy * scale_y)
                    gx = max(0, min(gx, self.heatmap_resolution[0] - 1))
                    gy = max(0, min(gy, self.heatmap_resolution[1] - 1))
                    self.heatmap[gy, gx] += 1.0

                    # Track dwell times
                    tid = track.track_id
                    if tid not in self._track_first_seen:
                        self._track_first_seen[tid] = packet.timestamp
                    self._track_last_seen[tid] = packet.timestamp

        # Count events
        for event in packet.events:
            self.event_counts[event.event_type.value] += 1

    def finalize_tracks(self) -> None:
        """Compute dwell times for tracks that have ended."""
        to_remove = []
        current_time = time.time()

        for tid, last_seen in self._track_last_seen.items():
            if current_time - last_seen > 10.0:  # Track gone for 10s
                first_seen = self._track_first_seen.get(tid, last_seen)
                dwell = last_seen - first_seen
                if dwell > 0:
                    self.dwell_times.append(dwell)
                to_remove.append(tid)

        for tid in to_remove:
            self._track_first_seen.pop(tid, None)
            self._track_last_seen.pop(tid, None)

    def get_heatmap_normalized(self) -> np.ndarray:
        """Return heatmap normalized to 0-1 range."""
        max_val = self.heatmap.max()
        if max_val > 0:
            return self.heatmap / max_val
        return self.heatmap

    def get_stats(self) -> Dict:
        """Return analytics summary."""
        self.finalize_tracks()

        return {
            "camera_id": self.camera_id,
            "total_frames": self.total_frames,
            "total_detections": self.total_detections,
            "events_by_type": dict(self.event_counts),
            "false_alarm_count": self.false_alarm_count,
            "false_alarm_rate": (
                self.false_alarm_count / max(sum(self.event_counts.values()), 1)
            ),
            "dwell_times": {
                "count": len(self.dwell_times),
                "mean": float(np.mean(self.dwell_times)) if self.dwell_times else 0,
                "median": float(np.median(self.dwell_times)) if self.dwell_times else 0,
                "max": max(self.dwell_times) if self.dwell_times else 0,
                "min": min(self.dwell_times) if self.dwell_times else 0,
            },
            "uptime_seconds": time.time() - self.start_time,
        }

    def decay_heatmap(self, factor: float = 0.995) -> None:
        """Apply exponential decay to heatmap for temporal smoothing."""
        self.heatmap *= factor


class AnalyticsEngine:
    """Global analytics engine managing per-camera analytics."""

    def __init__(self, config: AnalyticsConfig) -> None:
        self.config = config
        self._cameras: Dict[str, CameraAnalytics] = {}

    def get_or_create(self, camera_id: str) -> CameraAnalytics:
        if camera_id not in self._cameras:
            self._cameras[camera_id] = CameraAnalytics(
                camera_id, self.config.heatmap_resolution
            )
        return self._cameras[camera_id]

    def update(self, packet: FramePacket) -> None:
        """Update analytics for a frame packet."""
        analytics = self.get_or_create(packet.camera_id)
        analytics.update(packet)

    def get_heatmap(self, camera_id: str) -> Optional[np.ndarray]:
        """Get normalized heatmap for a camera."""
        analytics = self._cameras.get(camera_id)
        if analytics is None:
            return None
        return analytics.get_heatmap_normalized()

    def get_all_stats(self) -> Dict[str, Dict]:
        """Get stats for all cameras."""
        return {
            cam_id: analytics.get_stats()
            for cam_id, analytics in self._cameras.items()
        }

    def get_camera_stats(self, camera_id: str) -> Optional[Dict]:
        analytics = self._cameras.get(camera_id)
        if analytics:
            return analytics.get_stats()
        return None

    def record_false_alarm(self, camera_id: str) -> None:
        """Record a false alarm for accuracy tracking."""
        analytics = self._cameras.get(camera_id)
        if analytics:
            analytics.false_alarm_count += 1

    def export_heatmaps(self) -> Dict[str, List[List[float]]]:
        """Export all heatmaps as nested lists for JSON serialization."""
        return {
            cam_id: analytics.get_heatmap_normalized().tolist()
            for cam_id, analytics in self._cameras.items()
        }

    def decay_all(self) -> None:
        """Apply decay to all heatmaps."""
        for analytics in self._cameras.values():
            analytics.decay_heatmap()
