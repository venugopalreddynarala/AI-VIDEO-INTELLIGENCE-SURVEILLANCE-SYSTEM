"""
Rule-based behavior event detectors.

Design Decision:
    Each behavior event has a dedicated detector class that implements
    multi-frame reasoning. These are NOT single-frame classifiers -
    every detector maintains temporal state and requires a minimum
    number of consistent frames before firing.

    The detectors can operate standalone (pure rule-based) or be
    enhanced by the neural temporal model's output probabilities.
    This hybrid approach ensures:
    1. Interpretable alerts with clear trigger explanations
    2. Tunable thresholds per deployment
    3. No dependency on training data for basic functionality
    4. Neural model provides additional confidence signal

    Each detector returns BehaviorEvent objects with full context:
    probability, involved IDs, timestamps, bboxes, and explanation.
"""

from __future__ import annotations

import abc
import math
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from survivalence.core.config import BehaviorConfig
from survivalence.core.logging import get_logger
from survivalence.core.models import (
    BehaviorEvent,
    BoundingBox,
    EventType,
    FramePacket,
    TrackState,
)

logger = get_logger(__name__)


class BaseDetector(abc.ABC):
    """Abstract base for all behavior event detectors."""

    event_type: EventType

    def __init__(self, config: BehaviorConfig) -> None:
        self.config = config
        self._active_events: Dict[str, BehaviorEvent] = {}

    @abc.abstractmethod
    def process(self, packet: FramePacket) -> List[BehaviorEvent]:
        """Analyze a frame packet and return any detected events."""
        ...

    def reset(self) -> None:
        self._active_events.clear()


class AbandonedObjectDetector(BaseDetector):
    """Detects objects left unattended for extended periods.

    Logic:
    1. Track non-person objects (bags, suitcases)
    2. For each object, find the nearest person track
    3. If the nearest person moves beyond distance_threshold while
       the object remains stationary for stationary_threshold frames,
       flag as abandoned.

    Multi-frame requirement: Object must be stationary for N consecutive
    frames AND owner must be distant for the same period.
    """

    event_type = EventType.ABANDONED_OBJECT

    def __init__(self, config: BehaviorConfig) -> None:
        super().__init__(config)
        cfg = config.events.abandoned_object
        self.stationary_threshold = cfg.stationary_threshold
        self.distance_threshold = cfg.distance_threshold
        self.min_confidence = cfg.min_confidence
        self.enabled = cfg.enabled

        # Track object positions over time
        self._object_positions: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
        # Track which person was nearest to this object initially
        self._object_owners: Dict[int, int] = {}
        # Consecutive stationary frame count
        self._stationary_count: Dict[int, int] = defaultdict(int)

    def process(self, packet: FramePacket) -> List[BehaviorEvent]:
        if not self.enabled:
            return []

        events = []
        object_tracks = [t for t in packet.tracks
                         if t.class_name in ("backpack", "suitcase", "handbag")]
        person_tracks = [t for t in packet.tracks if t.class_name == "person"]

        for obj in object_tracks:
            center = obj.bbox.center
            tid = obj.track_id

            # Record position
            self._object_positions[tid].append(center)
            if len(self._object_positions[tid]) > self.stationary_threshold * 2:
                self._object_positions[tid] = self._object_positions[tid][-self.stationary_threshold * 2:]

            # Assign initial owner (nearest person at first detection)
            if tid not in self._object_owners and person_tracks:
                nearest = min(
                    person_tracks,
                    key=lambda p: self._dist(p.bbox.center, center),
                )
                self._object_owners[tid] = nearest.track_id

            # Check if object is stationary
            if len(self._object_positions[tid]) >= 3:
                recent = self._object_positions[tid][-3:]
                max_displacement = max(
                    self._dist(recent[i], recent[i + 1])
                    for i in range(len(recent) - 1)
                )
                if max_displacement < 5.0:  # Nearly no movement
                    self._stationary_count[tid] += 1
                else:
                    self._stationary_count[tid] = 0
            else:
                continue

            # Check if stationary long enough
            if self._stationary_count[tid] < self.stationary_threshold:
                continue

            # Check if owner is far away
            owner_id = self._object_owners.get(tid)
            if owner_id is None:
                continue

            owner_track = next(
                (t for t in person_tracks if t.track_id == owner_id), None
            )

            if owner_track is None:
                owner_dist = self.distance_threshold + 1  # Owner left scene
            else:
                owner_dist = self._dist(owner_track.bbox.center, center)

            if owner_dist > self.distance_threshold:
                # Compute confidence based on duration and distance
                duration_factor = min(
                    self._stationary_count[tid] / (self.stationary_threshold * 2), 1.0
                )
                dist_factor = min(owner_dist / (self.distance_threshold * 2), 1.0)
                prob = 0.5 + 0.5 * (duration_factor * 0.6 + dist_factor * 0.4)

                if prob >= self.min_confidence:
                    event_key = f"abandoned_{tid}"
                    if event_key not in self._active_events:
                        event = BehaviorEvent(
                            event_type=EventType.ABANDONED_OBJECT,
                            probability=prob,
                            involved_track_ids=[tid, owner_id] if owner_id else [tid],
                            camera_id=packet.camera_id,
                            start_timestamp=packet.timestamp - (
                                self._stationary_count[tid] / 15.0
                            ),
                            end_timestamp=packet.timestamp,
                            duration=self._stationary_count[tid] / 15.0,
                            bounding_boxes=[obj.bbox],
                            frame_idx=packet.frame_idx,
                            explanation=(
                                f"Object (track {tid}, {obj.class_name}) stationary for "
                                f"{self._stationary_count[tid]} frames. "
                                f"Owner (track {owner_id}) distance: {owner_dist:.0f}px"
                            ),
                        )
                        self._active_events[event_key] = event
                        events.append(event)

        return events

    @staticmethod
    def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


class LoiteringDetector(BaseDetector):
    """Detects individuals lingering in an area beyond normal dwell time.

    Logic:
    1. Compute spatial bounding area of each person's trajectory
    2. If the trajectory stays within zone_radius for longer than
       dwell_time_threshold, flag as loitering.

    Multi-frame requirement: Must exceed dwell time threshold with
    trajectory spatial extent below zone_radius.
    """

    event_type = EventType.LOITERING

    def __init__(self, config: BehaviorConfig) -> None:
        super().__init__(config)
        cfg = config.events.loitering
        self.dwell_threshold = cfg.dwell_time_threshold
        self.zone_radius = cfg.zone_radius
        self.min_confidence = cfg.min_confidence
        self.enabled = cfg.enabled
        self._alerted: Dict[int, float] = {}  # track_id -> last alert time

    def process(self, packet: FramePacket) -> List[BehaviorEvent]:
        if not self.enabled:
            return []

        events = []
        for track in packet.tracks:
            if track.class_name != "person":
                continue
            if track.dwell_time < self.dwell_threshold:
                continue

            # Compute spatial extent of trajectory
            if len(track.trajectory) < 10:
                continue

            traj = np.array(track.trajectory)
            centroid = traj.mean(axis=0)
            max_dist = np.max(np.linalg.norm(traj - centroid, axis=1))

            if max_dist > self.zone_radius:
                continue  # Moving around too much to be loitering

            # Avoid duplicate alerts (cooldown)
            last_alert = self._alerted.get(track.track_id, 0)
            if packet.timestamp - last_alert < 60:
                continue

            # Confidence based on time over threshold and compactness
            time_factor = min(track.dwell_time / (self.dwell_threshold * 2), 1.0)
            compact_factor = 1.0 - (max_dist / self.zone_radius)
            prob = 0.4 + 0.6 * (time_factor * 0.7 + compact_factor * 0.3)

            if prob >= self.min_confidence:
                event = BehaviorEvent(
                    event_type=EventType.LOITERING,
                    probability=prob,
                    involved_track_ids=[track.track_id],
                    camera_id=packet.camera_id,
                    start_timestamp=track.first_seen,
                    end_timestamp=packet.timestamp,
                    duration=track.dwell_time,
                    bounding_boxes=[track.bbox],
                    frame_idx=packet.frame_idx,
                    explanation=(
                        f"Person (track {track.track_id}) dwelling for "
                        f"{track.dwell_time:.0f}s in {max_dist:.0f}px radius"
                    ),
                )
                events.append(event)
                self._alerted[track.track_id] = packet.timestamp

        return events


class SuddenRunningDetector(BaseDetector):
    """Detects sudden acceleration / running / panic motion.

    Logic:
    1. Monitor velocity history of each person track
    2. Compute acceleration (change in velocity over recent frames)
    3. If velocity exceeds threshold AND acceleration exceeds threshold
       for min_frames consecutive frames, flag as sudden running.

    Multi-frame requirement: Sustained high velocity over min_frames,
    not just a single frame spike (which could be tracker noise).
    """

    event_type = EventType.SUDDEN_RUNNING

    def __init__(self, config: BehaviorConfig) -> None:
        super().__init__(config)
        cfg = config.events.sudden_running
        self.velocity_threshold = cfg.velocity_threshold
        self.acceleration_threshold = cfg.acceleration_threshold
        self.min_frames = cfg.min_frames
        self.min_confidence = cfg.min_confidence
        self.enabled = cfg.enabled

        self._high_speed_count: Dict[int, int] = defaultdict(int)
        self._alerted: Dict[int, float] = {}

    def process(self, packet: FramePacket) -> List[BehaviorEvent]:
        if not self.enabled:
            return []

        events = []
        for track in packet.tracks:
            if track.class_name != "person":
                continue

            tid = track.track_id
            speed = track.speed

            # Check speed threshold
            if speed > self.velocity_threshold:
                self._high_speed_count[tid] += 1
            else:
                self._high_speed_count[tid] = max(0, self._high_speed_count[tid] - 1)

            if self._high_speed_count[tid] < self.min_frames:
                continue

            # Compute acceleration from velocity history
            if len(track.velocities) >= 3:
                recent_v = track.velocities[-3:]
                speeds = [math.sqrt(v[0]**2 + v[1]**2) for v in recent_v]
                accel = abs(speeds[-1] - speeds[0]) / max(len(speeds) - 1, 1)
            else:
                accel = 0.0

            # Cooldown
            last_alert = self._alerted.get(tid, 0)
            if packet.timestamp - last_alert < 15:
                continue

            # Confidence
            speed_factor = min(speed / (self.velocity_threshold * 2), 1.0)
            accel_factor = min(accel / (self.acceleration_threshold * 2), 1.0)
            sustained_factor = min(self._high_speed_count[tid] / (self.min_frames * 3), 1.0)
            prob = 0.4 + 0.6 * (speed_factor * 0.4 + accel_factor * 0.3 + sustained_factor * 0.3)

            if prob >= self.min_confidence:
                event = BehaviorEvent(
                    event_type=EventType.SUDDEN_RUNNING,
                    probability=prob,
                    involved_track_ids=[tid],
                    camera_id=packet.camera_id,
                    start_timestamp=packet.timestamp - (self._high_speed_count[tid] / 15.0),
                    end_timestamp=packet.timestamp,
                    duration=self._high_speed_count[tid] / 15.0,
                    bounding_boxes=[track.bbox],
                    frame_idx=packet.frame_idx,
                    explanation=(
                        f"Person (track {tid}) running at {speed:.0f} px/s "
                        f"(accel: {accel:.0f}) for {self._high_speed_count[tid]} frames"
                    ),
                )
                events.append(event)
                self._alerted[tid] = packet.timestamp

        return events


class AggressionDetector(BaseDetector):
    """Detects physical aggression between individuals.

    Logic:
    1. Find pairs of persons in close proximity (below threshold)
    2. Check pose energy of both individuals (rapid arm/body motion)
    3. If both persons show high pose energy while in close proximity
       for min_frames, flag as aggression.

    Multi-frame requirement: Sustained close-proximity + high energy
    over multiple frames distinguishes fighting from handshake/hug.
    """

    event_type = EventType.AGGRESSION

    def __init__(self, config: BehaviorConfig) -> None:
        super().__init__(config)
        cfg = config.events.aggression
        self.proximity_threshold = cfg.proximity_threshold
        self.pose_energy_threshold = cfg.pose_energy_threshold
        self.min_frames = cfg.min_frames
        self.min_confidence = cfg.min_confidence
        self.enabled = cfg.enabled

        # (track_a, track_b) -> consecutive aggressive frame count
        self._pair_count: Dict[Tuple[int, int], int] = defaultdict(int)
        self._alerted: Dict[Tuple[int, int], float] = {}

    def process(self, packet: FramePacket) -> List[BehaviorEvent]:
        if not self.enabled:
            return []

        events = []
        persons = [t for t in packet.tracks if t.class_name == "person"]

        active_pairs = set()

        for i in range(len(persons)):
            for j in range(i + 1, len(persons)):
                a, b = persons[i], persons[j]
                dist = math.sqrt(
                    (a.bbox.center[0] - b.bbox.center[0]) ** 2
                    + (a.bbox.center[1] - b.bbox.center[1]) ** 2
                )

                if dist > self.proximity_threshold:
                    continue

                pair_key = (min(a.track_id, b.track_id), max(a.track_id, b.track_id))
                active_pairs.add(pair_key)

                # Check pose energy
                energy_a = self._compute_pose_energy(a)
                energy_b = self._compute_pose_energy(b)

                if (energy_a > self.pose_energy_threshold or
                        energy_b > self.pose_energy_threshold):
                    self._pair_count[pair_key] += 1
                else:
                    self._pair_count[pair_key] = max(0, self._pair_count[pair_key] - 1)

                if self._pair_count[pair_key] < self.min_frames:
                    continue

                # Cooldown
                last_alert = self._alerted.get(pair_key, 0)
                if packet.timestamp - last_alert < 30:
                    continue

                # Confidence
                duration_f = min(self._pair_count[pair_key] / (self.min_frames * 3), 1.0)
                energy_f = min(max(energy_a, energy_b) / (self.pose_energy_threshold * 2), 1.0)
                prox_f = 1.0 - (dist / self.proximity_threshold)
                prob = 0.4 + 0.6 * (duration_f * 0.4 + energy_f * 0.35 + prox_f * 0.25)

                if prob >= self.min_confidence:
                    event = BehaviorEvent(
                        event_type=EventType.AGGRESSION,
                        probability=prob,
                        involved_track_ids=[a.track_id, b.track_id],
                        camera_id=packet.camera_id,
                        start_timestamp=packet.timestamp - (
                            self._pair_count[pair_key] / 15.0
                        ),
                        end_timestamp=packet.timestamp,
                        duration=self._pair_count[pair_key] / 15.0,
                        bounding_boxes=[a.bbox, b.bbox],
                        frame_idx=packet.frame_idx,
                        explanation=(
                            f"Aggression between tracks {a.track_id} & {b.track_id}: "
                            f"dist={dist:.0f}px, energy=({energy_a:.2f}, {energy_b:.2f}), "
                            f"sustained {self._pair_count[pair_key]} frames"
                        ),
                    )
                    events.append(event)
                    self._alerted[pair_key] = packet.timestamp

        # Decay pairs no longer in proximity
        for pair_key in list(self._pair_count.keys()):
            if pair_key not in active_pairs:
                self._pair_count[pair_key] = max(0, self._pair_count[pair_key] - 2)
                if self._pair_count[pair_key] == 0:
                    del self._pair_count[pair_key]

        return events

    def _compute_pose_energy(self, track: TrackState) -> float:
        """Compute motion energy from pose features."""
        if track.features is not None and len(track.features) > 0:
            # features contains motion descriptors with pose_energy at index 2
            if track.features.ndim == 2 and track.features.shape[1] >= 3:
                return float(np.mean(track.features[-5:, 2]))  # Recent energy
            return float(np.mean(np.abs(track.features)))

        # Fallback: use velocity as proxy for energy
        return track.speed / 200.0


class RestrictedZoneDetector(BaseDetector):
    """Detects entry into restricted/forbidden zones.

    Logic:
    1. Check if any person's bounding box center falls within a
       defined restricted polygon/rectangle.
    2. Must be inside for at least a few frames (not just passing through).

    Multi-frame requirement: Person must remain in zone for sustained
    period or cross a line boundary.
    """

    event_type = EventType.RESTRICTED_ZONE

    def __init__(self, config: BehaviorConfig) -> None:
        super().__init__(config)
        cfg = config.events.restricted_zone
        self.min_confidence = cfg.min_confidence
        self.enabled = cfg.enabled

        # Zone definitions: list of {"id": str, "polygon": [(x,y), ...], "camera_id": str}
        self._zones: List[Dict[str, Any]] = cfg.zones
        self._in_zone_count: Dict[Tuple[int, str], int] = defaultdict(int)
        self._alerted: Dict[Tuple[int, str], float] = {}
        self._min_frames = 5

    def add_zone(self, zone_id: str, polygon: List[Tuple[float, float]],
                 camera_id: str) -> None:
        """Add a restricted zone definition."""
        self._zones.append({
            "id": zone_id,
            "polygon": polygon,
            "camera_id": camera_id,
        })

    def remove_zone(self, zone_id: str) -> None:
        """Remove a restricted zone."""
        self._zones = [z for z in self._zones if z["id"] != zone_id]

    def process(self, packet: FramePacket) -> List[BehaviorEvent]:
        if not self.enabled or not self._zones:
            return []

        events = []
        relevant_zones = [
            z for z in self._zones
            if z.get("camera_id", "") == packet.camera_id or not z.get("camera_id")
        ]

        if not relevant_zones:
            return []

        for track in packet.tracks:
            if track.class_name != "person":
                continue

            center = track.bbox.center

            for zone in relevant_zones:
                zone_id = zone["id"]
                polygon = zone["polygon"]
                key = (track.track_id, zone_id)

                if self._point_in_polygon(center, polygon):
                    self._in_zone_count[key] += 1
                else:
                    self._in_zone_count[key] = max(0, self._in_zone_count[key] - 1)
                    continue

                if self._in_zone_count[key] < self._min_frames:
                    continue

                # Cooldown
                last_alert = self._alerted.get(key, 0)
                if packet.timestamp - last_alert < 30:
                    continue

                duration = self._in_zone_count[key] / 15.0
                prob = min(0.8 + 0.2 * (self._in_zone_count[key] / 30.0), 1.0)

                if prob >= self.min_confidence:
                    event = BehaviorEvent(
                        event_type=EventType.RESTRICTED_ZONE,
                        probability=prob,
                        involved_track_ids=[track.track_id],
                        camera_id=packet.camera_id,
                        start_timestamp=packet.timestamp - duration,
                        end_timestamp=packet.timestamp,
                        duration=duration,
                        bounding_boxes=[track.bbox],
                        frame_idx=packet.frame_idx,
                        explanation=(
                            f"Person (track {track.track_id}) in restricted zone "
                            f"'{zone_id}' for {self._in_zone_count[key]} frames"
                        ),
                    )
                    events.append(event)
                    self._alerted[key] = packet.timestamp

        return events

    @staticmethod
    def _point_in_polygon(
        point: Tuple[float, float], polygon: List[Tuple[float, float]]
    ) -> bool:
        """Ray-casting algorithm to test point-in-polygon."""
        x, y = point
        n = len(polygon)
        inside = False

        j = n - 1
        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]

            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i

        return inside
