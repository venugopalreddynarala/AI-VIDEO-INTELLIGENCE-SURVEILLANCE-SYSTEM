"""
Risk Engine - Alert generation, severity classification, and evidence capture.

Design Decision:
    The risk engine sits at the top of the pipeline and makes the final
    decision about whether a behavior event warrants an alert. It provides:

    1. Severity classification based on configurable probability ranges
    2. Alert deduplication with cooldown periods
    3. Alert escalation (severity increases if event persists)
    4. Evidence capture (snapshot + video clip on alert)
    5. Alert lifecycle management (active -> acknowledged -> resolved)

    The engine does NOT modify detection/tracking results. It only
    consumes BehaviorEvents and produces Alerts.
"""

from __future__ import annotations

import os
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np

from survivalence.core.config import RiskEngineConfig, StorageConfig
from survivalence.core.logging import get_logger
from survivalence.core.models import (
    AlertSchema,
    AlertStatus,
    BehaviorEvent,
    BoundingBoxSchema,
    EventType,
    FramePacket,
    Severity,
)
from survivalence.core.perf import Timer

logger = get_logger(__name__)


class Alert:
    """Internal alert representation with lifecycle management."""

    def __init__(self, event: BehaviorEvent, severity: Severity) -> None:
        self.alert_id = str(uuid.uuid4())
        self.event = event
        self.severity = severity
        self.status = AlertStatus.ACTIVE
        self.created_at = time.time()
        self.updated_at = time.time()
        self.escalation_count = 0
        self.snapshot_path: Optional[str] = None
        self.clip_path: Optional[str] = None
        self.reviewed_by: Optional[str] = None

    def escalate(self) -> None:
        """Increase severity by one level."""
        levels = [Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL]
        current_idx = levels.index(self.severity)
        if current_idx < len(levels) - 1:
            self.severity = levels[current_idx + 1]
            self.escalation_count += 1
            self.updated_at = time.time()

    def to_schema(self) -> AlertSchema:
        """Convert to API schema."""
        return AlertSchema(
            alert_id=self.alert_id,
            event_type=self.event.event_type,
            severity=self.severity,
            probability=self.event.probability,
            camera_id=self.event.camera_id,
            involved_track_ids=self.event.involved_track_ids,
            start_time=datetime.fromtimestamp(
                self.event.start_timestamp, tz=timezone.utc
            ).isoformat(),
            end_time=datetime.fromtimestamp(
                self.event.end_timestamp, tz=timezone.utc
            ).isoformat() if self.event.end_timestamp else None,
            duration=self.event.duration,
            bounding_boxes=[
                BoundingBoxSchema(
                    x1=bb.x1, y1=bb.y1, x2=bb.x2, y2=bb.y2,
                    confidence=bb.confidence, class_name=bb.class_name,
                )
                for bb in self.event.bounding_boxes
            ],
            snapshot_url=self.snapshot_path,
            clip_url=self.clip_path,
            explanation=self.event.explanation,
            status=self.status,
            reviewed_by=self.reviewed_by,
        )


class RiskEngine:
    """Central risk assessment and alert management engine.

    Processes behavior events, applies severity rules, deduplicates,
    escalates persistent threats, and captures evidence.
    """

    def __init__(
        self,
        config: RiskEngineConfig,
        storage_config: Optional[StorageConfig] = None,
    ) -> None:
        self.config = config
        self.storage_config = storage_config

        # Active alerts indexed by dedup key
        self._active_alerts: Dict[str, Alert] = {}
        self._alert_history: List[Alert] = []

        # Cooldown tracking: dedup_key -> last alert timestamp
        self._cooldowns: Dict[str, float] = {}

        # Escalation tracking: dedup_key -> first seen at this severity
        self._escalation_timers: Dict[str, float] = {}

        # Callbacks for alert notification
        self._alert_callbacks: List[Callable[[Alert], None]] = []

        # Frame buffer for clip capture
        self._frame_buffers: Dict[str, List[Tuple[float, np.ndarray]]] = defaultdict(list)
        self._max_buffer_frames = config.clip_duration * 15  # Approx frames

    def register_callback(self, callback: Callable[[Alert], None]) -> None:
        """Register a callback invoked on every new/escalated alert."""
        self._alert_callbacks.append(callback)

    def process(self, packet: FramePacket) -> List[Alert]:
        """Process a frame packet's behavior events into alerts.

        Args:
            packet: FramePacket with events populated.

        Returns:
            List of new or escalated alerts from this frame.
        """
        with Timer("risk_engine") as t:
            # Buffer frame for evidence clips
            cam_id = packet.camera_id
            self._frame_buffers[cam_id].append(
                (packet.timestamp, packet.frame.copy())
            )
            if len(self._frame_buffers[cam_id]) > self._max_buffer_frames:
                self._frame_buffers[cam_id].pop(0)

            new_alerts = []

            for event in packet.events:
                alert = self._process_event(event, packet)
                if alert is not None:
                    new_alerts.append(alert)

        packet.processing_times["risk_engine"] = t.elapsed_ms
        return new_alerts

    def _process_event(self, event: BehaviorEvent, packet: FramePacket) -> Optional[Alert]:
        """Process a single behavior event."""
        dedup_key = self._dedup_key(event)

        # Check cooldown
        last_alert_time = self._cooldowns.get(dedup_key, 0)
        if time.time() - last_alert_time < self.config.alert_cooldown:
            # Check escalation
            return self._check_escalation(dedup_key, event)

        # Classify severity
        severity = self._classify_severity(event.probability)

        # Check max active alerts
        if len(self._active_alerts) >= self.config.max_active_alerts:
            self._evict_lowest_severity()

        # Create alert
        alert = Alert(event, severity)

        # Capture evidence
        if self.config.snapshot_on_alert:
            alert.snapshot_path = self._save_snapshot(packet, event)

        # Store and notify
        self._active_alerts[dedup_key] = alert
        self._alert_history.append(alert)
        self._cooldowns[dedup_key] = time.time()
        self._escalation_timers[dedup_key] = time.time()

        # Invoke callbacks
        for callback in self._alert_callbacks:
            try:
                callback(alert)
            except Exception as e:
                logger.error("Alert callback error", error=str(e))

        logger.warning("ALERT",
                       type=event.event_type.value,
                       severity=severity.value,
                       probability=f"{event.probability:.2f}",
                       camera=event.camera_id,
                       tracks=event.involved_track_ids,
                       explanation=event.explanation)

        return alert

    def _check_escalation(self, dedup_key: str, event: BehaviorEvent) -> Optional[Alert]:
        """Check if an existing alert should be escalated."""
        alert = self._active_alerts.get(dedup_key)
        if alert is None:
            return None

        elapsed = time.time() - self._escalation_timers.get(dedup_key, time.time())

        should_escalate = False
        if alert.severity == Severity.MEDIUM and elapsed > self.config.escalation.medium_after:
            should_escalate = True
        elif alert.severity == Severity.HIGH and elapsed > self.config.escalation.high_after:
            should_escalate = True

        if should_escalate and alert.severity != Severity.CRITICAL:
            alert.escalate()
            self._escalation_timers[dedup_key] = time.time()
            alert.event = event  # Update with latest event data

            for callback in self._alert_callbacks:
                try:
                    callback(alert)
                except Exception:
                    pass

            logger.warning("ALERT ESCALATED",
                           alert_id=alert.alert_id,
                           new_severity=alert.severity.value)
            return alert

        return None

    def _classify_severity(self, probability: float) -> Severity:
        """Map probability to severity level using configured ranges."""
        levels = self.config.severity_levels
        if levels.critical[0] <= probability <= levels.critical[1]:
            return Severity.CRITICAL
        elif levels.high[0] <= probability < levels.high[1]:
            return Severity.HIGH
        elif levels.medium[0] <= probability < levels.medium[1]:
            return Severity.MEDIUM
        return Severity.LOW

    def _dedup_key(self, event: BehaviorEvent) -> str:
        """Generate deduplication key for an event."""
        track_key = "_".join(str(t) for t in sorted(event.involved_track_ids))
        return f"{event.event_type.value}:{event.camera_id}:{track_key}"

    def _save_snapshot(self, packet: FramePacket, event: BehaviorEvent) -> Optional[str]:
        """Save an evidence snapshot with annotations."""
        if self.storage_config is None:
            return None

        try:
            snapshots_dir = self.storage_config.snapshots_dir
            os.makedirs(snapshots_dir, exist_ok=True)

            # Annotate frame
            frame = packet.frame.copy()
            for bbox in event.bounding_boxes:
                cv2.rectangle(
                    frame,
                    (int(bbox.x1), int(bbox.y1)),
                    (int(bbox.x2), int(bbox.y2)),
                    (0, 0, 255), 2
                )
            # Add text overlay
            label = f"{event.event_type.value} P={event.probability:.2f}"
            cv2.putText(frame, label, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            timestamp_str = datetime.fromtimestamp(
                event.start_timestamp, tz=timezone.utc
            ).strftime("%Y%m%d_%H%M%S")
            filename = f"{event.camera_id}_{event.event_type.value}_{timestamp_str}.jpg"
            path = os.path.join(snapshots_dir, filename)

            cv2.imwrite(path, frame)
            return path

        except Exception as e:
            logger.error("Failed to save snapshot", error=str(e))
            return None

    def save_evidence_clip(
        self, camera_id: str, start_time: float, duration: float = 10.0
    ) -> Optional[str]:
        """Save a video clip from the frame buffer.

        Args:
            camera_id: Camera to extract clip from.
            start_time: Start timestamp of the clip.
            duration: Duration in seconds.

        Returns:
            Path to saved clip, or None.
        """
        if self.storage_config is None:
            return None

        try:
            clips_dir = self.storage_config.clips_dir
            os.makedirs(clips_dir, exist_ok=True)

            buffer = self._frame_buffers.get(camera_id, [])
            if not buffer:
                return None

            end_time = start_time + duration
            clip_frames = [
                (ts, frame) for ts, frame in buffer
                if start_time <= ts <= end_time
            ]

            if not clip_frames:
                return None

            timestamp_str = datetime.fromtimestamp(
                start_time, tz=timezone.utc
            ).strftime("%Y%m%d_%H%M%S")
            filename = f"{camera_id}_clip_{timestamp_str}.mp4"
            path = os.path.join(clips_dir, filename)

            h, w = clip_frames[0][1].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(path, fourcc, 15.0, (w, h))

            for _, frame in clip_frames:
                writer.write(frame)

            writer.release()
            return path

        except Exception as e:
            logger.error("Failed to save clip", error=str(e))
            return None

    def _evict_lowest_severity(self) -> None:
        """Remove the oldest low-severity alert to make room."""
        low_alerts = [
            (k, a) for k, a in self._active_alerts.items()
            if a.severity == Severity.LOW
        ]
        if low_alerts:
            key, _ = min(low_alerts, key=lambda x: x[1].created_at)
            del self._active_alerts[key]

    # -----------------------------------------------------------------------
    # Alert lifecycle management
    # -----------------------------------------------------------------------

    def acknowledge_alert(self, alert_id: str, user: str = "") -> bool:
        """Mark an alert as acknowledged."""
        for alert in self._active_alerts.values():
            if alert.alert_id == alert_id:
                alert.status = AlertStatus.ACKNOWLEDGED
                alert.reviewed_by = user
                alert.updated_at = time.time()
                return True
        return False

    def resolve_alert(self, alert_id: str, user: str = "") -> bool:
        """Mark an alert as resolved."""
        for key, alert in list(self._active_alerts.items()):
            if alert.alert_id == alert_id:
                alert.status = AlertStatus.RESOLVED
                alert.reviewed_by = user
                alert.updated_at = time.time()
                del self._active_alerts[key]
                return True
        return False

    def mark_false_alarm(self, alert_id: str, user: str = "") -> bool:
        """Mark an alert as false alarm (useful for training data)."""
        for key, alert in list(self._active_alerts.items()):
            if alert.alert_id == alert_id:
                alert.status = AlertStatus.FALSE_ALARM
                alert.reviewed_by = user
                alert.updated_at = time.time()
                del self._active_alerts[key]
                return True
        # Check history
        for alert in self._alert_history:
            if alert.alert_id == alert_id:
                alert.status = AlertStatus.FALSE_ALARM
                alert.reviewed_by = user
                return True
        return False

    # -----------------------------------------------------------------------
    # Queries
    # -----------------------------------------------------------------------

    @property
    def active_alerts(self) -> List[Alert]:
        return list(self._active_alerts.values())

    @property
    def active_alert_count(self) -> int:
        return len(self._active_alerts)

    def get_alerts(
        self,
        camera_id: Optional[str] = None,
        event_type: Optional[EventType] = None,
        min_severity: Optional[Severity] = None,
        limit: int = 100,
    ) -> List[AlertSchema]:
        """Query alert history with optional filters."""
        results = []
        severity_order = {
            Severity.LOW: 0, Severity.MEDIUM: 1,
            Severity.HIGH: 2, Severity.CRITICAL: 3,
        }

        for alert in reversed(self._alert_history):
            if camera_id and alert.event.camera_id != camera_id:
                continue
            if event_type and alert.event.event_type != event_type:
                continue
            if min_severity and severity_order.get(alert.severity, 0) < severity_order.get(min_severity, 0):
                continue
            results.append(alert.to_schema())
            if len(results) >= limit:
                break

        return results

    def get_stats(self) -> Dict[str, Any]:
        """Get risk engine statistics."""
        type_counts = defaultdict(int)
        severity_counts = defaultdict(int)
        false_alarms = 0

        for alert in self._alert_history:
            type_counts[alert.event.event_type.value] += 1
            severity_counts[alert.severity.value] += 1
            if alert.status == AlertStatus.FALSE_ALARM:
                false_alarms += 1

        total = len(self._alert_history)
        return {
            "active_alerts": self.active_alert_count,
            "total_alerts": total,
            "events_by_type": dict(type_counts),
            "events_by_severity": dict(severity_counts),
            "false_alarm_count": false_alarms,
            "false_alarm_rate": false_alarms / max(total, 1),
        }
