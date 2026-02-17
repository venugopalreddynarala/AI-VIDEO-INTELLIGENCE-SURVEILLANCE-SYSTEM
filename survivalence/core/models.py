"""
Core data models shared across all modules.

Design Decision:
    We use frozen dataclasses for immutable pipeline data and Pydantic
    models for API serialization. This separation ensures the hot path
    (frame processing) avoids Pydantic overhead while the API layer
    gets full validation.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class EventType(str, Enum):
    ABANDONED_OBJECT = "abandoned_object"
    LOITERING = "loitering"
    SUDDEN_RUNNING = "sudden_running"
    AGGRESSION = "aggression"
    RESTRICTED_ZONE = "restricted_zone"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class AlertStatus(str, Enum):
    ACTIVE = "active"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"
    FALSE_ALARM = "false_alarm"


# ---------------------------------------------------------------------------
# Pipeline dataclasses (hot path - no Pydantic overhead)
# ---------------------------------------------------------------------------

@dataclass
class BoundingBox:
    """Axis-aligned bounding box in pixel coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 0.0
    class_name: str = "person"
    class_id: int = 0

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def area(self) -> float:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    def to_tlwh(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.width, self.height)

    def to_xyxy(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def iou(self, other: BoundingBox) -> float:
        xi1 = max(self.x1, other.x1)
        yi1 = max(self.y1, other.y1)
        xi2 = min(self.x2, other.x2)
        yi2 = min(self.y2, other.y2)
        inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0


@dataclass
class Detection:
    """Single object detection in a frame."""
    bbox: BoundingBox
    frame_idx: int
    timestamp: float
    camera_id: str = ""


@dataclass
class Keypoints:
    """Pose keypoints for a detected person (COCO 17-point format)."""
    points: np.ndarray  # Shape: (17, 3) - x, y, confidence
    person_bbox: BoundingBox = None

    @property
    def valid_points(self) -> np.ndarray:
        """Return only keypoints above confidence threshold."""
        mask = self.points[:, 2] > 0.3
        return self.points[mask]


@dataclass
class TrackState:
    """State of a tracked object across frames."""
    track_id: int
    bbox: BoundingBox
    trajectory: List[Tuple[float, float]] = field(default_factory=list)
    velocities: List[Tuple[float, float]] = field(default_factory=list)
    keypoints: Optional[Keypoints] = None
    class_name: str = "person"
    age: int = 0                    # Frames since track creation
    time_since_update: int = 0      # Frames since last detection match
    first_seen: float = 0.0
    last_seen: float = 0.0
    camera_id: str = ""
    features: Optional[np.ndarray] = None  # Appearance / motion features

    @property
    def dwell_time(self) -> float:
        """Seconds this track has existed."""
        return self.last_seen - self.first_seen if self.first_seen > 0 else 0.0

    @property
    def current_velocity(self) -> Optional[Tuple[float, float]]:
        if self.velocities:
            return self.velocities[-1]
        return None

    @property
    def speed(self) -> float:
        v = self.current_velocity
        if v is None:
            return 0.0
        return (v[0] ** 2 + v[1] ** 2) ** 0.5


@dataclass
class FramePacket:
    """Complete processing packet for a single frame.

    Flows through the pipeline: ingestion -> detection -> tracking -> pose
    -> behavior -> risk_engine, accumulating results at each stage.
    """
    frame: np.ndarray               # BGR image (H, W, 3)
    frame_idx: int
    timestamp: float
    camera_id: str
    resolution: Tuple[int, int] = (0, 0)
    detections: List[Detection] = field(default_factory=list)
    tracks: List[TrackState] = field(default_factory=list)
    events: List[BehaviorEvent] = field(default_factory=list)
    processing_times: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Event / Alert models
# ---------------------------------------------------------------------------

@dataclass
class BehaviorEvent:
    """A detected behavior event with full context."""
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    event_type: EventType = EventType.LOITERING
    probability: float = 0.0
    involved_track_ids: List[int] = field(default_factory=list)
    camera_id: str = ""
    start_timestamp: float = 0.0
    end_timestamp: float = 0.0
    duration: float = 0.0
    bounding_boxes: List[BoundingBox] = field(default_factory=list)
    snapshot_path: Optional[str] = None
    clip_path: Optional[str] = None
    explanation: str = ""
    frame_idx: int = 0

    @property
    def severity(self) -> Severity:
        if self.probability >= 0.9:
            return Severity.CRITICAL
        elif self.probability >= 0.7:
            return Severity.HIGH
        elif self.probability >= 0.4:
            return Severity.MEDIUM
        return Severity.LOW


# We need a forward reference fix - FramePacket references BehaviorEvent
# which is defined after it. We re-set the type hint here:
FramePacket.__dataclass_fields__["events"].default_factory = list


# ---------------------------------------------------------------------------
# API / Pydantic models (serialization layer)
# ---------------------------------------------------------------------------

class BoundingBoxSchema(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 0.0
    class_name: str = "person"


class AlertSchema(BaseModel):
    alert_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    event_type: EventType
    severity: Severity
    probability: float
    camera_id: str
    involved_track_ids: List[int] = []
    start_time: str  # ISO format
    end_time: Optional[str] = None
    duration: float = 0.0
    bounding_boxes: List[BoundingBoxSchema] = []
    snapshot_url: Optional[str] = None
    clip_url: Optional[str] = None
    explanation: str = ""
    status: AlertStatus = AlertStatus.ACTIVE
    reviewed_by: Optional[str] = None


class CameraStatsSchema(BaseModel):
    camera_id: str
    name: str
    fps: float = 0.0
    latency_ms: float = 0.0
    total_detections: int = 0
    active_tracks: int = 0
    alerts_last_hour: int = 0
    false_alarm_rate: float = 0.0
    uptime_seconds: float = 0.0
    status: str = "active"


class HeatmapSchema(BaseModel):
    camera_id: str
    resolution: Tuple[int, int]
    data: List[List[float]]       # 2D grid of occupancy values
    timestamp: str


class AnalyticsQuerySchema(BaseModel):
    camera_id: Optional[str] = None
    event_type: Optional[EventType] = None
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    min_severity: Optional[Severity] = None
    limit: int = 100
    offset: int = 0


class ReviewItemSchema(BaseModel):
    item_id: str
    event_type: EventType
    probability: float
    camera_id: str
    timestamp: str
    snapshot_url: Optional[str] = None
    clip_url: Optional[str] = None
    status: str = "pending"       # pending | approved | rejected
    label: Optional[str] = None
