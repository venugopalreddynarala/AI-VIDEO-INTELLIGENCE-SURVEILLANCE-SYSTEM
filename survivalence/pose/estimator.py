"""
Pose Estimation and Motion Descriptor Extraction.

Design Decision:
    We use YOLOv8-Pose for joint keypoint estimation because it runs within
    the same Ultralytics ecosystem as our detector, shares CUDA context, and
    provides COCO 17-keypoint output suitable for action recognition.

    Motion descriptors are computed from keypoint sequences over time:
    - Limb angles and angular velocities
    - Body centroid displacement
    - Pose energy (sum of joint displacements per frame)
    - Upper/lower body ratio of motion

    These descriptors feed into the temporal behavior model.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from survivalence.core.config import PoseConfig
from survivalence.core.logging import get_logger
from survivalence.core.models import BoundingBox, FramePacket, Keypoints, TrackState
from survivalence.core.perf import Timer

logger = get_logger(__name__)

# COCO 17 keypoint names
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# Skeleton connections for visualization
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),       # Head
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
    (5, 11), (6, 12), (11, 12),            # Torso
    (11, 13), (13, 15), (12, 14), (14, 16),  # Legs
]


class PoseEstimator:
    """Estimates human body pose and extracts motion descriptors.

    For each tracked person, estimates 17 COCO keypoints and computes
    a motion feature vector that captures movement dynamics over time.
    """

    def __init__(self, config: PoseConfig, device: str = "auto") -> None:
        self.config = config
        self.device = self._resolve_device(device)
        self.model = None
        # Store per-track keypoint history for motion descriptors
        self._keypoint_history: Dict[int, List[np.ndarray]] = {}
        self._max_history = 30

    def _resolve_device(self, device: str) -> str:
        if torch is None:
            return "cpu"
        if device == "auto":
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        if "cuda" in device and not torch.cuda.is_available():
            return "cpu"
        return device

    def load(self) -> None:
        """Load YOLOv8-Pose model."""
        try:
            from ultralytics import YOLO
            logger.info("Loading pose model", model=self.config.model)
            self.model = YOLO(self.config.model)
            # Warmup
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self.model.predict(dummy, device=self.device, verbose=False)
            logger.info("Pose model loaded", device=self.device)
        except Exception as e:
            logger.error("Failed to load pose model", error=str(e))
            raise

    def estimate(self, packet: FramePacket) -> FramePacket:
        """Run pose estimation and attach keypoints to tracked persons.

        Associates pose detections with tracked bounding boxes using IoU
        matching, then computes motion descriptors.
        """
        if self.model is None or not self.config.enabled:
            return packet

        if not packet.tracks:
            return packet

        person_tracks = [t for t in packet.tracks if t.class_name == "person"]
        if not person_tracks:
            return packet

        with Timer("pose") as t:
            results = self.model.predict(
                packet.frame,
                device=self.device,
                conf=self.config.confidence_threshold,
                verbose=False,
            )

            if results and len(results) > 0 and results[0].keypoints is not None:
                kps_data = results[0].keypoints.data.cpu().numpy()  # (N, 17, 3)
                pose_boxes = results[0].boxes

                if pose_boxes is not None and len(pose_boxes) > 0:
                    pose_xyxy = pose_boxes.xyxy.cpu().numpy()

                    # Match pose detections to tracks by IoU
                    self._assign_poses_to_tracks(
                        person_tracks, kps_data, pose_xyxy
                    )

        packet.processing_times["pose"] = t.elapsed_ms
        return packet

    def _assign_poses_to_tracks(
        self,
        tracks: List[TrackState],
        keypoints_batch: np.ndarray,
        pose_boxes: np.ndarray,
    ) -> None:
        """Match pose detections to tracks and compute features."""
        for track in tracks:
            best_iou = 0.0
            best_idx = -1

            for i in range(len(pose_boxes)):
                pose_bbox = BoundingBox(
                    x1=pose_boxes[i][0], y1=pose_boxes[i][1],
                    x2=pose_boxes[i][2], y2=pose_boxes[i][3],
                )
                iou_val = track.bbox.iou(pose_bbox)
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_idx = i

            if best_idx >= 0 and best_iou > 0.3:
                kps = keypoints_batch[best_idx]  # (17, 3)
                track.keypoints = Keypoints(
                    points=kps,
                    person_bbox=track.bbox,
                )

                # Update keypoint history for motion descriptors
                if track.track_id not in self._keypoint_history:
                    self._keypoint_history[track.track_id] = []
                self._keypoint_history[track.track_id].append(kps.copy())
                if len(self._keypoint_history[track.track_id]) > self._max_history:
                    self._keypoint_history[track.track_id].pop(0)

                # Compute motion features
                track.features = self.compute_motion_features(track.track_id)

    def compute_motion_features(self, track_id: int) -> Optional[np.ndarray]:
        """Compute a motion feature vector from keypoint history.

        Features (per frame pair):
        - Body centroid displacement (2)
        - Pose energy (1) - sum of all joint displacements
        - Upper body energy (1)
        - Lower body energy (1)
        - Arm extension ratio (2)
        - Leg spread ratio (1)
        - Torso lean angle (1)
        Total per-frame: 9 features

        Returns:
            Feature vector of shape (sequence_length, 9) flattened, or None.
        """
        history = self._keypoint_history.get(track_id)
        if history is None or len(history) < 2:
            return None

        features = []
        for i in range(1, len(history)):
            prev = history[i - 1]
            curr = history[i]

            # Only use keypoints with sufficient confidence
            valid_prev = prev[:, 2] > 0.3
            valid_curr = curr[:, 2] > 0.3
            valid = valid_prev & valid_curr

            if valid.sum() < 5:
                features.append(np.zeros(9))
                continue

            # Centroid displacement
            centroid_prev = prev[valid, :2].mean(axis=0)
            centroid_curr = curr[valid, :2].mean(axis=0)
            centroid_disp = centroid_curr - centroid_prev

            # Pose energy: sum of all joint displacements
            displacements = np.linalg.norm(
                curr[valid, :2] - prev[valid, :2], axis=1
            )
            pose_energy = displacements.sum()

            # Upper body energy (shoulders, elbows, wrists: indices 5-10)
            upper_idx = [5, 6, 7, 8, 9, 10]
            upper_valid = valid_prev[upper_idx] & valid_curr[upper_idx]
            if upper_valid.any():
                upper_energy = np.linalg.norm(
                    curr[upper_idx][upper_valid, :2] -
                    prev[upper_idx][upper_valid, :2], axis=1
                ).sum()
            else:
                upper_energy = 0.0

            # Lower body energy (hips, knees, ankles: indices 11-16)
            lower_idx = [11, 12, 13, 14, 15, 16]
            lower_valid = valid_prev[lower_idx] & valid_curr[lower_idx]
            if lower_valid.any():
                lower_energy = np.linalg.norm(
                    curr[lower_idx][lower_valid, :2] -
                    prev[lower_idx][lower_valid, :2], axis=1
                ).sum()
            else:
                lower_energy = 0.0

            # Arm extension (wrist distance from shoulder / bbox height)
            arm_ext_l = self._limb_extension(curr, 5, 9)
            arm_ext_r = self._limb_extension(curr, 6, 10)

            # Leg spread (ankle-to-ankle distance / bbox width)
            leg_spread = self._joint_distance(curr, 15, 16)

            # Torso lean angle
            lean = self._torso_lean(curr)

            feat = np.array([
                centroid_disp[0], centroid_disp[1],
                pose_energy, upper_energy, lower_energy,
                arm_ext_l, arm_ext_r, leg_spread, lean,
            ])
            features.append(feat)

        return np.array(features, dtype=np.float32)

    @staticmethod
    def _limb_extension(kps: np.ndarray, joint_a: int, joint_b: int) -> float:
        if kps[joint_a, 2] > 0.3 and kps[joint_b, 2] > 0.3:
            return float(np.linalg.norm(kps[joint_b, :2] - kps[joint_a, :2]))
        return 0.0

    @staticmethod
    def _joint_distance(kps: np.ndarray, joint_a: int, joint_b: int) -> float:
        if kps[joint_a, 2] > 0.3 and kps[joint_b, 2] > 0.3:
            return float(np.linalg.norm(kps[joint_a, :2] - kps[joint_b, :2]))
        return 0.0

    @staticmethod
    def _torso_lean(kps: np.ndarray) -> float:
        """Compute torso lean angle from shoulder and hip midpoints."""
        # Shoulder midpoint
        if kps[5, 2] > 0.3 and kps[6, 2] > 0.3:
            shoulder_mid = (kps[5, :2] + kps[6, :2]) / 2
        else:
            return 0.0
        # Hip midpoint
        if kps[11, 2] > 0.3 and kps[12, 2] > 0.3:
            hip_mid = (kps[11, :2] + kps[12, :2]) / 2
        else:
            return 0.0

        diff = shoulder_mid - hip_mid
        angle = float(np.arctan2(diff[0], -diff[1]))  # Lean from vertical
        return angle

    def get_keypoint_history(self, track_id: int) -> List[np.ndarray]:
        """Return keypoint history for a track."""
        return self._keypoint_history.get(track_id, [])

    def cleanup_track(self, track_id: int) -> None:
        """Remove keypoint history for a deleted track."""
        self._keypoint_history.pop(track_id, None)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None
