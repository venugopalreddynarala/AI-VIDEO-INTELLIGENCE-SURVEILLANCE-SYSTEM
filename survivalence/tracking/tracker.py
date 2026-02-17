"""
ByteTrack-style multi-object tracker.

Design Decision:
    We implement a clean ByteTrack-inspired tracker from scratch rather than
    pulling in a heavy external library. This gives us:
    1. Full control over trajectory history and feature extraction
    2. Ability to attach custom metadata (pose, velocity) per track
    3. Deterministic behavior for testing
    4. No dependency conflicts

    The tracker uses the Hungarian algorithm (linear assignment via lap/scipy)
    with IoU-based matching in two stages:
    - Stage 1: Match high-confidence detections to existing tracks
    - Stage 2: Match remaining low-confidence detections to unmatched tracks

    Kalman filtering smooths predictions between matched detections.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from survivalence.core.config import TrackingConfig
from survivalence.core.logging import get_logger
from survivalence.core.models import (
    BoundingBox,
    Detection,
    FramePacket,
    TrackState,
)
from survivalence.core.perf import Timer

logger = get_logger(__name__)


class KalmanBoxTracker:
    """Kalman filter for bounding box tracking in image space.

    State vector: [x_center, y_center, area, aspect_ratio, vx, vy, va]
    """

    _count = 0

    def __init__(self, bbox: BoundingBox, track_id: Optional[int] = None) -> None:
        from filterpy.kalman import KalmanFilter

        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        # State transition matrix
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ], dtype=np.float64)

        # Measurement matrix
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0],
        ], dtype=np.float64)

        # Tuned noise matrices
        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        # Initialize state from first detection
        z = self._bbox_to_z(bbox)
        self.kf.x[:4] = z.reshape(4, 1)

        if track_id is not None:
            self.id = track_id
        else:
            KalmanBoxTracker._count += 1
            self.id = KalmanBoxTracker._count

        self.age = 0
        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.confidence = bbox.confidence
        self.class_name = bbox.class_name
        self.class_id = bbox.class_id

    @staticmethod
    def _bbox_to_z(bbox: BoundingBox) -> np.ndarray:
        """Convert bounding box to measurement vector [cx, cy, area, ratio]."""
        w = bbox.x2 - bbox.x1
        h = bbox.y2 - bbox.y1
        cx = bbox.x1 + w / 2
        cy = bbox.y1 + h / 2
        area = w * h
        ratio = w / max(h, 1e-6)
        return np.array([cx, cy, area, ratio])

    @staticmethod
    def _z_to_bbox(z: np.ndarray) -> BoundingBox:
        """Convert state vector back to bounding box."""
        cx, cy, area, ratio = z.flatten()[:4]
        area = max(area, 1.0)
        ratio = max(ratio, 1e-6)
        w = np.sqrt(area * ratio)
        h = area / max(w, 1e-6)
        return BoundingBox(
            x1=cx - w / 2,
            y1=cy - h / 2,
            x2=cx + w / 2,
            y2=cy + h / 2,
        )

    def predict(self) -> BoundingBox:
        """Advance state and return predicted bbox."""
        if self.kf.x[6] + self.kf.x[2] <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self._z_to_bbox(self.kf.x)

    def update(self, bbox: BoundingBox) -> None:
        """Update state with a matched detection."""
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.confidence = bbox.confidence
        z = self._bbox_to_z(bbox)
        self.kf.update(z.reshape(4, 1))

    @property
    def state_bbox(self) -> BoundingBox:
        return self._z_to_bbox(self.kf.x)

    @property
    def velocity(self) -> Tuple[float, float]:
        """Return (vx, vy) from Kalman state."""
        return (float(self.kf.x[4]), float(self.kf.x[5]))


def iou_matrix(
    boxes_a: List[BoundingBox], boxes_b: List[BoundingBox]
) -> np.ndarray:
    """Compute pairwise IoU matrix between two sets of bounding boxes."""
    n, m = len(boxes_a), len(boxes_b)
    if n == 0 or m == 0:
        return np.zeros((n, m))

    a = np.array([[b.x1, b.y1, b.x2, b.y2] for b in boxes_a])
    b = np.array([[b.x1, b.y1, b.x2, b.y2] for b in boxes_b])

    xi1 = np.maximum(a[:, 0:1], b[:, 0:1].T)
    yi1 = np.maximum(a[:, 1:2], b[:, 1:2].T)
    xi2 = np.minimum(a[:, 2:3], b[:, 2:3].T)
    yi2 = np.minimum(a[:, 3:4], b[:, 3:4].T)

    inter = np.maximum(0, xi2 - xi1) * np.maximum(0, yi2 - yi1)

    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])

    union = area_a[:, None] + area_b[None, :] - inter
    iou = np.where(union > 0, inter / union, 0)
    return iou


class MultiObjectTracker:
    """ByteTrack-style multi-object tracker with trajectory history.

    Maintains persistent track IDs, trajectory histories, and velocity
    estimates for all tracked objects.
    """

    def __init__(self, config: TrackingConfig) -> None:
        self.config = config
        self._trackers: Dict[int, KalmanBoxTracker] = {}
        self._trajectories: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
        self._velocities: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
        self._first_seen: Dict[int, float] = {}
        self._last_seen: Dict[int, float] = {}
        self._camera_tracks: Dict[str, Dict[int, KalmanBoxTracker]] = {}

        bt = config.bytetrack
        self.high_thresh = bt.track_thresh
        self.match_thresh = bt.match_thresh
        self.max_age = bt.track_buffer
        self.max_trajectory = config.trajectory.max_history

    def update(self, packet: FramePacket) -> FramePacket:
        """Process detections and update tracks.

        Implements two-stage ByteTrack matching:
        1. High confidence detections -> existing tracks (IoU)
        2. Low confidence detections -> remaining tracks (IoU)

        Args:
            packet: FramePacket with detections populated.

        Returns:
            Same packet with tracks populated.
        """
        with Timer("tracking") as t:
            tracks = self._update_internal(packet)

        packet.tracks = tracks
        packet.processing_times["tracking"] = t.elapsed_ms
        return packet

    def _update_internal(self, packet: FramePacket) -> List[TrackState]:
        timestamp = packet.timestamp
        camera_id = packet.camera_id

        # Split detections by confidence
        det_high = [d for d in packet.detections if d.bbox.confidence >= self.high_thresh]
        det_low = [d for d in packet.detections
                   if d.bbox.confidence < self.high_thresh and d.bbox.confidence >= 0.1]

        # Predict all existing tracks
        predicted_bboxes = {}
        for tid, tracker in list(self._trackers.items()):
            pred_bbox = tracker.predict()
            predicted_bboxes[tid] = pred_bbox

        # Stage 1: Match high-confidence detections to tracks
        active_tids = list(self._trackers.keys())
        matched_t, matched_d, unmatched_tids, unmatched_dets = self._match(
            active_tids, predicted_bboxes, det_high, self.match_thresh
        )

        # Update matched tracks
        for tid, det_idx in zip(matched_t, matched_d):
            self._trackers[tid].update(det_high[det_idx].bbox)
            center = det_high[det_idx].bbox.center
            self._update_trajectory(tid, center, timestamp)

        # Stage 2: Match low-confidence detections to remaining tracks
        if det_low and unmatched_tids:
            matched_t2, matched_d2, unmatched_tids, _ = self._match(
                unmatched_tids, predicted_bboxes, det_low, 0.5
            )
            for tid, det_idx in zip(matched_t2, matched_d2):
                self._trackers[tid].update(det_low[det_idx].bbox)
                center = det_low[det_idx].bbox.center
                self._update_trajectory(tid, center, timestamp)

        # Create new tracks for unmatched high-confidence detections
        for det_idx in unmatched_dets:
            det = det_high[det_idx]
            tracker = KalmanBoxTracker(det.bbox)
            self._trackers[tracker.id] = tracker
            self._first_seen[tracker.id] = timestamp
            center = det.bbox.center
            self._update_trajectory(tracker.id, center, timestamp)

        # Remove dead tracks
        dead_ids = [
            tid for tid, tracker in self._trackers.items()
            if tracker.time_since_update > self.max_age
        ]
        for tid in dead_ids:
            del self._trackers[tid]

        # Build output TrackState list
        tracks = []
        for tid, tracker in self._trackers.items():
            if tracker.time_since_update > 0 and tracker.hits < 3:
                continue  # Don't output tentative unconfirmed tracks

            self._last_seen[tid] = timestamp
            bbox = tracker.state_bbox
            bbox.confidence = tracker.confidence
            bbox.class_name = tracker.class_name
            bbox.class_id = tracker.class_id

            track = TrackState(
                track_id=tid,
                bbox=bbox,
                trajectory=list(self._trajectories.get(tid, [])),
                velocities=list(self._velocities.get(tid, [])),
                class_name=tracker.class_name,
                age=tracker.age,
                time_since_update=tracker.time_since_update,
                first_seen=self._first_seen.get(tid, timestamp),
                last_seen=self._last_seen.get(tid, timestamp),
                camera_id=camera_id,
            )
            tracks.append(track)

        return tracks

    def _match(
        self,
        track_ids: List[int],
        predicted_bboxes: Dict[int, BoundingBox],
        detections: List[Detection],
        threshold: float,
    ) -> Tuple[List[int], List[int], List[int], List[int]]:
        """Hungarian matching between tracks and detections using IoU.

        Returns:
            (matched_track_ids, matched_det_indices,
             unmatched_track_ids, unmatched_det_indices)
        """
        if not track_ids or not detections:
            return [], [], list(track_ids), list(range(len(detections)))

        pred_boxes = [predicted_bboxes[tid] for tid in track_ids]
        det_boxes = [d.bbox for d in detections]

        iou = iou_matrix(pred_boxes, det_boxes)
        cost = 1.0 - iou

        # Hungarian assignment
        row_indices, col_indices = linear_sum_assignment(cost)

        matched_tracks = []
        matched_dets = []
        unmatched_tracks = set(range(len(track_ids)))
        unmatched_dets_set = set(range(len(detections)))

        for r, c in zip(row_indices, col_indices):
            if iou[r, c] >= (1.0 - threshold):
                # Wait, threshold is match_thresh (0.8 means high IoU needed)
                # Actually ByteTrack uses IoU > threshold for matching
                pass
            if cost[r, c] > threshold:
                continue
            matched_tracks.append(track_ids[r])
            matched_dets.append(c)
            unmatched_tracks.discard(r)
            unmatched_dets_set.discard(c)

        return (
            matched_tracks,
            matched_dets,
            [track_ids[i] for i in unmatched_tracks],
            list(unmatched_dets_set),
        )

    def _update_trajectory(
        self, track_id: int, center: Tuple[float, float], timestamp: float
    ) -> None:
        """Update trajectory and compute velocity for a track."""
        traj = self._trajectories[track_id]
        traj.append(center)
        if len(traj) > self.max_trajectory:
            traj.pop(0)

        # Compute velocity (pixels per second)
        if len(traj) >= 2:
            dx = traj[-1][0] - traj[-2][0]
            dy = traj[-1][1] - traj[-2][1]
            # Approximate dt from frame rate
            dt = 1.0 / max(self.config.bytetrack.frame_rate, 1)
            vx = dx / dt
            vy = dy / dt
            self._velocities[track_id].append((vx, vy))
            if len(self._velocities[track_id]) > self.max_trajectory:
                self._velocities[track_id].pop(0)

    def get_track(self, track_id: int) -> Optional[TrackState]:
        """Get current state of a specific track."""
        tracker = self._trackers.get(track_id)
        if tracker is None:
            return None
        bbox = tracker.state_bbox
        bbox.confidence = tracker.confidence
        bbox.class_name = tracker.class_name
        return TrackState(
            track_id=track_id,
            bbox=bbox,
            trajectory=list(self._trajectories.get(track_id, [])),
            velocities=list(self._velocities.get(track_id, [])),
            class_name=tracker.class_name,
            age=tracker.age,
            time_since_update=tracker.time_since_update,
            first_seen=self._first_seen.get(track_id, 0),
            last_seen=self._last_seen.get(track_id, 0),
        )

    @property
    def active_track_count(self) -> int:
        return len(self._trackers)

    @property
    def total_tracks_created(self) -> int:
        return KalmanBoxTracker._count

    def reset(self) -> None:
        """Reset all tracking state."""
        self._trackers.clear()
        self._trajectories.clear()
        self._velocities.clear()
        self._first_seen.clear()
        self._last_seen.clear()
        KalmanBoxTracker._count = 0
