"""
Real-time object detector for live camera feeds.

Uses YOLOv8s for accurate inference on each frame, with optional pose
estimation via YOLOv8s-pose. Designed to integrate directly with the
FrameStreamer — no FramePacket overhead.

Returns simple detection dicts that can be:
  • Drawn on the frame (server-side via OpenCV)
  • Sent to the dashboard (via WebSocket JSON)

Supports basic track ID assignment using centroid IoU matching
so bounding boxes keep stable IDs across frames.
"""

from __future__ import annotations

import time
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

from survivalence.core.logging import get_logger

logger = get_logger(__name__)

# COCO classes we care about for surveillance
SURVEILLANCE_CLASSES: Dict[int, str] = {
    0: "person",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    28: "suitcase",
    39: "bottle",
    41: "cup",
    43: "knife",
    63: "laptop",
    67: "cell phone",
}

# Per-class minimum confidence thresholds.
# Small / easily confused objects need higher confidence to avoid false positives.
CLASS_MIN_CONFIDENCE: Dict[str, float] = {
    "person":     0.45,
    "backpack":   0.50,
    "umbrella":   0.50,
    "handbag":    0.55,
    "suitcase":   0.50,
    "bottle":     0.55,
    "cup":        0.55,
    "knife":      0.50,
    "laptop":     0.55,
    "cell phone": 0.60,
}

# Minimum bounding-box area (in pixels) per class.
# Detections smaller than this are almost certainly noise.
CLASS_MIN_AREA: Dict[str, int] = {
    "person":     2500,   # ~50×50
    "backpack":   800,
    "umbrella":   600,
    "handbag":    400,
    "suitcase":   1000,
    "bottle":     300,
    "cup":        200,
    "knife":      200,
    "laptop":     1500,
    "cell phone": 400,
}

# How many consecutive frames a NEW detection must appear before it is shown.
# This eliminates one-off false positives that flicker in a single frame.
CONFIRM_FRAMES = 3

# COCO keypoint names (17 keypoints for pose estimation)
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# Skeleton connections for drawing pose
SKELETON_CONNECTIONS = [
    (0, 1), (0, 2), (1, 3), (2, 4),           # head
    (5, 6),                                      # shoulders
    (5, 7), (7, 9),                              # left arm
    (6, 8), (8, 10),                             # right arm
    (5, 11), (6, 12),                            # torso
    (11, 12),                                    # hips
    (11, 13), (13, 15),                          # left leg
    (12, 14), (14, 16),                          # right leg
]

# Colors for bounding boxes (BGR for OpenCV)
COLORS_BGR = [
    (52, 211, 153),   # green
    (255, 140, 78),    # blue-ish
    (36, 191, 251),    # yellow-ish
    (250, 139, 167),   # pink
    (113, 113, 248),   # red
    (250, 165, 96),    # cyan-ish
    (52, 211, 153),    # green
    (8, 179, 234),     # orange
    (182, 114, 244),   # purple
]

# Pose skeleton colors (BGR)
POSE_COLORS_BGR = [
    (0, 255, 255),     # yellow — head
    (0, 255, 255),
    (0, 255, 255),
    (0, 255, 255),
    (0, 255, 255),
    (0, 255, 0),       # green — torso
    (0, 255, 0),
    (255, 165, 0),     # orange — arms
    (255, 165, 0),
    (255, 100, 100),   # light blue — wrists
    (255, 100, 100),
    (147, 20, 255),    # pink — hips
    (147, 20, 255),
    (255, 0, 0),       # blue — legs
    (255, 0, 0),
    (255, 50, 50),
    (255, 50, 50),
]


def _iou(boxA: Tuple, boxB: Tuple) -> float:
    """Compute IoU between two (x1,y1,x2,y2) boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter + 1e-6)


class SimpleTracker:
    """Lightweight centroid + IoU tracker for stable track IDs.

    Matches detections across frames using IoU. Assigns new IDs
    for unmatched detections, removes stale tracks after max_age frames.
    Includes a confirmation counter that requires new detections to be
    seen in CONFIRM_FRAMES consecutive frames before they are emitted.
    """

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 30):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self._next_id = 1
        self._tracks: Dict[int, Dict] = {}  # track_id -> {box, age, class, confirmed, hits}

    def update(self, detections: List[Dict]) -> List[Dict]:
        """Match detections to existing tracks, return detections with track_id."""
        if not detections:
            # Age out all tracks
            to_remove = []
            for tid, tk in self._tracks.items():
                tk["age"] += 1
                if tk["age"] > self.max_age:
                    to_remove.append(tid)
            for tid in to_remove:
                del self._tracks[tid]
            return []

        # Build cost matrix: existing tracks vs new detections
        track_ids = list(self._tracks.keys())
        matched_tracks = set()
        matched_dets = set()
        results = []

        # Greedy IoU matching
        if track_ids:
            ious = []
            for ti, tid in enumerate(track_ids):
                tk = self._tracks[tid]
                for di, det in enumerate(detections):
                    iou_val = _iou(tk["box"], (det["x1"], det["y1"], det["x2"], det["y2"]))
                    if iou_val > self.iou_threshold:
                        ious.append((iou_val, ti, di, tid))

            # Sort by IoU descending
            ious.sort(key=lambda x: x[0], reverse=True)
            for iou_val, ti, di, tid in ious:
                if ti in matched_tracks or di in matched_dets:
                    continue
                matched_tracks.add(ti)
                matched_dets.add(di)
                det = detections[di]
                det["track_id"] = tid
                prev = self._tracks[tid]
                hits = prev.get("hits", CONFIRM_FRAMES) + 1
                was_confirmed = prev.get("confirmed", True)
                now_confirmed = was_confirmed or hits >= CONFIRM_FRAMES
                self._tracks[tid] = {
                    "box": (det["x1"], det["y1"], det["x2"], det["y2"]),
                    "age": 0,
                    "class": det.get("class", "person"),
                    "confirmed": now_confirmed,
                    "hits": hits,
                }
                if now_confirmed:
                    results.append(det)

        # Unmatched detections → new tracks (tentative until confirmed)
        for di, det in enumerate(detections):
            if di not in matched_dets:
                tid = self._next_id
                self._next_id += 1
                det["track_id"] = tid
                self._tracks[tid] = {
                    "box": (det["x1"], det["y1"], det["x2"], det["y2"]),
                    "age": 0,
                    "class": det.get("class", "person"),
                    "confirmed": False,
                    "hits": 1,
                }
                # Only emit if confirmation is disabled (CONFIRM_FRAMES <= 1)
                if CONFIRM_FRAMES <= 1:
                    self._tracks[tid]["confirmed"] = True
                    results.append(det)

        # Remove stale unmatched tracks
        for ti, tid in enumerate(track_ids):
            if ti not in matched_tracks:
                self._tracks[tid]["age"] += 1
                if self._tracks[tid]["age"] > self.max_age:
                    del self._tracks[tid]

        return results


class RealtimeDetector:
    """YOLOv8s based real-time detector for camera feeds with optional
    pose estimation.

    Runs inference on individual frames and returns detection dicts
    compatible with the frame_streamer's draw_detections().

    Thread-safe: can be called from multiple camera capture threads
    (internally uses a lock for model inference).
    """

    def __init__(
        self,
        model_name: str = "yolov8s.pt",
        pose_model_name: str = "yolov8s-pose.pt",
        confidence: float = 0.25,
        iou_threshold: float = 0.45,
        input_size: int = 640,
        target_classes: Optional[set] = None,
        enable_pose: bool = True,
        enable_emotions: bool = True,
    ):
        self.model_name = model_name
        self.pose_model_name = pose_model_name
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        self.target_classes = target_classes or set(SURVEILLANCE_CLASSES.keys())
        self.enable_pose = enable_pose
        self.enable_emotions = enable_emotions
        self.model = None
        self.pose_model = None
        self.emotion_detector = None
        self.intent_predictor = None
        self.device = "cpu"
        self._lock = threading.Lock()
        self._pose_lock = threading.Lock()
        self._loaded = False
        self._pose_loaded = False
        self._emotion_loaded = False
        self._intent_loaded = False
        self._trackers: Dict[str, SimpleTracker] = {}  # per-camera tracker
        self._inference_count = 0
        self._total_inference_ms = 0.0
        self._pose_inference_count = 0
        self._total_pose_ms = 0.0

    def load(self) -> bool:
        """Load the YOLOv8s detection model. Returns True on success."""
        try:
            from ultralytics import YOLO
            import torch

            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
            logger.info("Loading realtime detector",
                       model=self.model_name, device=self.device)

            self.model = YOLO(self.model_name)

            # Warmup
            dummy = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
            self.model.predict(
                dummy,
                device=self.device,
                verbose=False,
                conf=self.confidence,
            )

            self._loaded = True
            logger.info("Realtime detector loaded and warmed up",
                       model=self.model_name, device=self.device)
            return True

        except Exception as e:
            logger.error("Failed to load realtime detector", error=str(e))
            return False

    def load_pose(self) -> bool:
        """Load the YOLOv8s-pose model for skeleton estimation."""
        if not self.enable_pose:
            return False
        try:
            from ultralytics import YOLO

            logger.info("Loading pose estimation model",
                       model=self.pose_model_name, device=self.device)

            self.pose_model = YOLO(self.pose_model_name)

            # Warmup
            dummy = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
            self.pose_model.predict(
                dummy,
                device=self.device,
                verbose=False,
                conf=0.3,
            )

            self._pose_loaded = True
            logger.info("Pose estimation model loaded",
                       model=self.pose_model_name, device=self.device)
            return True

        except Exception as e:
            logger.warning("Failed to load pose model (pose disabled)", error=str(e))
            return False

    def load_emotions(self) -> bool:
        """Load the facial emotion detector."""
        if not self.enable_emotions:
            return False
        try:
            from survivalence.detection.emotion_detector import EmotionDetector

            logger.info("Loading facial emotion detector")
            self.emotion_detector = EmotionDetector(
                run_every_n_frames=4,
                confidence_threshold=0.35,
            )
            if self.emotion_detector.load():
                self._emotion_loaded = True
                logger.info("Facial emotion detector loaded")
                return True
            else:
                logger.warning("Emotion detector failed to load")
                return False
        except Exception as e:
            logger.warning("Could not load emotion detector", error=str(e))
            return False

    def load_intent_predictor(self) -> bool:
        """Load the behavioral intent predictor."""
        try:
            from survivalence.detection.intent_predictor import IntentPredictor

            logger.info("Loading behavioral intent predictor")
            self.intent_predictor = IntentPredictor()
            self._intent_loaded = True
            logger.info("Behavioral intent predictor loaded")
            return True
        except Exception as e:
            logger.warning("Could not load intent predictor", error=str(e))
            return False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def is_pose_loaded(self) -> bool:
        return self._pose_loaded

    @property
    def is_emotion_loaded(self) -> bool:
        return self._emotion_loaded

    def detect(self, frame: np.ndarray, camera_id: str = "default") -> List[Dict]:
        """Run detection on a single frame.

        Args:
            frame: BGR numpy array (from OpenCV).
            camera_id: Camera ID for track ID persistence.

        Returns:
            List of detection dicts with keys:
              x1, y1, x2, y2: pixel coordinates in frame
              x, y, w, h: bounding box (top-left + size) in frame pixels
              class: class name (e.g. "person")
              confidence: float 0-1
              track_id: stable track ID
              color_idx: color index for rendering
        """
        if not self._loaded or self.model is None:
            return []

        t0 = time.perf_counter()

        with self._lock:
            try:
                results = self.model.predict(
                    frame,
                    device=self.device,
                    conf=self.confidence,
                    iou=self.iou_threshold,
                    imgsz=self.input_size,
                    verbose=False,
                    classes=list(self.target_classes),
                )
            except Exception as e:
                logger.error("Detection inference failed", error=str(e))
                return []

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self._inference_count += 1
        self._total_inference_ms += elapsed_ms

        detections = []
        if results and len(results) > 0:
            result = results[0]
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy().astype(int)

                for i in range(len(xyxy)):
                    cls_id = int(cls_ids[i])
                    cls_name = SURVEILLANCE_CLASSES.get(cls_id, f"class_{cls_id}")
                    conf = float(confs[i])

                    # ── Per-class confidence gate ──
                    min_conf = CLASS_MIN_CONFIDENCE.get(cls_name, 0.45)
                    if conf < min_conf:
                        continue

                    x1, y1, x2, y2 = float(xyxy[i][0]), float(xyxy[i][1]), float(xyxy[i][2]), float(xyxy[i][3])

                    # ── Minimum bounding-box area gate ──
                    area = (x2 - x1) * (y2 - y1)
                    min_area = CLASS_MIN_AREA.get(cls_name, 200)
                    if area < min_area:
                        continue

                    detections.append({
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "x": x1, "y": y1,
                        "w": x2 - x1, "h": y2 - y1,
                        "class": cls_name,
                        "confidence": round(conf, 3),
                        "color_idx": cls_id % len(COLORS_BGR),
                    })

        # Apply tracking for stable IDs
        if camera_id not in self._trackers:
            self._trackers[camera_id] = SimpleTracker(iou_threshold=0.3, max_age=30)

        tracked = self._trackers[camera_id].update(detections)

        return tracked

    def detect_pose(self, frame: np.ndarray, camera_id: str = "default") -> List[Dict]:
        """Run pose estimation on a single frame.

        Returns list of pose dicts with keypoints for each person detected.
        Each dict: { x1, y1, x2, y2, confidence, keypoints: [[x,y,conf], ...] }
        """
        if not self._pose_loaded or self.pose_model is None:
            return []

        t0 = time.perf_counter()

        with self._pose_lock:
            try:
                results = self.pose_model.predict(
                    frame,
                    device=self.device,
                    conf=0.3,
                    iou=0.45,
                    imgsz=self.input_size,
                    verbose=False,
                )
            except Exception as e:
                logger.error("Pose inference failed", error=str(e))
                return []

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self._pose_inference_count += 1
        self._total_pose_ms += elapsed_ms

        poses = []
        if results and len(results) > 0:
            result = results[0]
            if hasattr(result, "keypoints") and result.keypoints is not None:
                kpts = result.keypoints
                boxes = result.boxes

                if kpts.data is not None and len(kpts.data) > 0:
                    kpts_np = kpts.data.cpu().numpy()  # (N, 17, 3)
                    xyxy = boxes.xyxy.cpu().numpy() if boxes is not None else None
                    confs = boxes.conf.cpu().numpy() if boxes is not None else None

                    for i in range(len(kpts_np)):
                        keypoints = []
                        for j in range(min(17, len(kpts_np[i]))):
                            kx, ky, kc = float(kpts_np[i][j][0]), float(kpts_np[i][j][1]), float(kpts_np[i][j][2])
                            keypoints.append([kx, ky, kc])

                        pose_dict = {
                            "keypoints": keypoints,
                            "confidence": round(float(confs[i]), 3) if confs is not None else 0.5,
                        }
                        if xyxy is not None and i < len(xyxy):
                            pose_dict.update({
                                "x1": float(xyxy[i][0]),
                                "y1": float(xyxy[i][1]),
                                "x2": float(xyxy[i][2]),
                                "y2": float(xyxy[i][3]),
                            })
                        poses.append(pose_dict)

        return poses

    def detect_emotions(
        self, frame: np.ndarray, detections: List[Dict], camera_id: str = "default"
    ) -> List[Dict]:
        """Run facial emotion detection on person crops.

        Args:
            frame: BGR numpy array (full frame).
            detections: Person detections from detect().
            camera_id: Camera ID for caching.

        Returns:
            List of emotion dicts (one per person detection).
        """
        if not self._emotion_loaded or self.emotion_detector is None:
            return []

        person_dets = [d for d in detections if d.get("class") == "person"]
        if not person_dets:
            return []

        return self.emotion_detector.detect_emotions(frame, person_dets, camera_id)

    def predict_intent(
        self,
        camera_id: str,
        detections: List[Dict],
        emotions: List[Dict],
        poses: List[Dict],
    ) -> List[Dict]:
        """Run behavioral intent prediction on tracked persons."""
        if not self._intent_loaded or self.intent_predictor is None:
            return []
        person_dets = [d for d in detections if d.get("class") == "person"]
        if not person_dets:
            return []
        return self.intent_predictor.predict(camera_id, person_dets, emotions, poses)

    @property
    def is_intent_loaded(self) -> bool:
        return self._intent_loaded

    def draw_on_frame(
        self,
        frame: np.ndarray,
        detections: List[Dict],
        poses: Optional[List[Dict]] = None,
        emotions: Optional[List[Dict]] = None,
        intents: Optional[List[Dict]] = None,
    ) -> np.ndarray:
        """Draw detection bounding boxes, labels, and pose skeletons on a frame.

        Args:
            frame: BGR numpy array.
            detections: List of detection dicts from detect().
            poses: Optional list of pose dicts from detect_pose().

        Returns:
            Frame with drawn detections and poses.
        """
        if cv2 is None:
            return frame

        out = frame.copy()
        h, w = out.shape[:2]

        for det in detections:
            x1, y1 = int(det["x1"]), int(det["y1"])
            x2, y2 = int(det["x2"]), int(det["y2"])
            color_idx = det.get("color_idx", 0) % len(COLORS_BGR)
            color = COLORS_BGR[color_idx]
            cls_name = det.get("class", "person")
            track_id = det.get("track_id", 0)
            conf = det.get("confidence", 0)

            # Main bounding box
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            # Corner accents (thicker)
            bw, bh = x2 - x1, y2 - y1
            cl = min(15, bw // 3, bh // 3)
            thick = 3
            # Top-left
            cv2.line(out, (x1, y1), (x1 + cl, y1), color, thick)
            cv2.line(out, (x1, y1), (x1, y1 + cl), color, thick)
            # Top-right
            cv2.line(out, (x2, y1), (x2 - cl, y1), color, thick)
            cv2.line(out, (x2, y1), (x2, y1 + cl), color, thick)
            # Bottom-left
            cv2.line(out, (x1, y2), (x1 + cl, y2), color, thick)
            cv2.line(out, (x1, y2), (x1, y2 - cl), color, thick)
            # Bottom-right
            cv2.line(out, (x2, y2), (x2 - cl, y2), color, thick)
            cv2.line(out, (x2, y2), (x2, y2 - cl), color, thick)

            # Label background + text
            label = f"{cls_name} #{track_id} {conf:.0%}"
            (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            # Background
            cv2.rectangle(out, (x1, y1 - lh - 10), (x1 + lw + 8, y1), color, -1)
            # Text
            cv2.putText(out, label, (x1 + 4, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

            # Confidence bar under the label
            bar_w = int((x2 - x1) * conf)
            cv2.rectangle(out, (x1, y2), (x1 + bar_w, y2 + 3), color, -1)

        # ── Draw pose skeletons ──
        if poses:
            for pose in poses:
                keypoints = pose.get("keypoints", [])
                if len(keypoints) < 17:
                    continue

                # Draw skeleton connections
                for (i, j) in SKELETON_CONNECTIONS:
                    if i < len(keypoints) and j < len(keypoints):
                        kp1 = keypoints[i]
                        kp2 = keypoints[j]
                        # Only draw if both keypoints are confident enough
                        if kp1[2] > 0.3 and kp2[2] > 0.3:
                            pt1 = (int(kp1[0]), int(kp1[1]))
                            pt2 = (int(kp2[0]), int(kp2[1]))
                            color_bone = POSE_COLORS_BGR[i % len(POSE_COLORS_BGR)]
                            cv2.line(out, pt1, pt2, color_bone, 2, cv2.LINE_AA)

                # Draw keypoints
                for ki, kp in enumerate(keypoints):
                    if kp[2] > 0.3:
                        pt = (int(kp[0]), int(kp[1]))
                        color_kp = POSE_COLORS_BGR[ki % len(POSE_COLORS_BGR)]
                        cv2.circle(out, pt, 3, color_kp, -1, cv2.LINE_AA)
                        cv2.circle(out, pt, 4, (0, 0, 0), 1, cv2.LINE_AA)

        # ── Draw emotion labels ──
        if emotions and self._emotion_loaded and self.emotion_detector:
            person_dets = [d for d in detections if d.get("class") == "person"]
            out = self.emotion_detector.draw_emotions_on_frame(out, emotions, person_dets)

        # ── Draw intent predictions ──
        if intents and self._intent_loaded:
            out = self._draw_intents(out, intents, detections)

        # HUD overlay
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(out, ts, (w - 220, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 140, 180), 1, cv2.LINE_AA)

        # REC indicator
        cv2.circle(out, (15, 18), 5, (0, 0, 255), -1)
        cv2.putText(out, "REC", (25, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)

        # LIVE badge
        cv2.putText(out, "LIVE", (60, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 120), 1, cv2.LINE_AA)

        # Detection count
        n = len(detections)
        persons = sum(1 for d in detections if d.get("class") == "person")
        count_text = f"Persons: {persons} | Total: {n}"
        cv2.putText(out, count_text, (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (78, 140, 255), 1, cv2.LINE_AA)

        # Model info
        model_label = self.model_name.replace(".pt", "").upper()
        if self._pose_loaded:
            model_label += "+POSE"
        if self._emotion_loaded:
            model_label += "+EMO"
        if self._intent_loaded:
            model_label += "+INTENT"
        cv2.putText(out, model_label, (w - 220, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 200, 255), 1, cv2.LINE_AA)

        # Avg inference time
        if self._inference_count > 0:
            avg_ms = self._total_inference_ms / self._inference_count
            fps_text = f"AI: {avg_ms:.0f}ms"
            cv2.putText(out, fps_text, (w - 90, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 200, 255), 1, cv2.LINE_AA)

        return out

    def get_info(self) -> Dict:
        """Return detector metadata."""
        avg_ms = (self._total_inference_ms / self._inference_count
                  if self._inference_count > 0 else 0)
        avg_pose_ms = (self._total_pose_ms / self._pose_inference_count
                       if self._pose_inference_count > 0 else 0)
        info = {
            "model": self.model_name,
            "pose_model": self.pose_model_name if self._pose_loaded else None,
            "device": self.device,
            "loaded": self._loaded,
            "pose_loaded": self._pose_loaded,
            "emotion_loaded": self._emotion_loaded,
            "confidence": self.confidence,
            "inference_count": self._inference_count,
            "avg_inference_ms": round(avg_ms, 1),
            "pose_inference_count": self._pose_inference_count,
            "avg_pose_ms": round(avg_pose_ms, 1),
            "tracked_cameras": list(self._trackers.keys()),
        }
        if self._emotion_loaded and self.emotion_detector:
            info["emotion_info"] = self.emotion_detector.get_info()
        info["intent_loaded"] = self._intent_loaded
        if self._intent_loaded and self.intent_predictor:
            info["intent_info"] = self.intent_predictor.get_info()
        return info

    def _draw_intents(
        self,
        frame: np.ndarray,
        intents: List[Dict],
        detections: List[Dict],
    ) -> np.ndarray:
        """Draw intent prediction labels on the frame."""
        if cv2 is None:
            return frame

        out = frame
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Build intent lookup by track_id
        intent_lookup = {i["track_id"]: i for i in intents}

        for det in detections:
            if det.get("class") != "person":
                continue
            tid = det.get("track_id", 0)
            intent_data = intent_lookup.get(tid)
            if not intent_data:
                continue

            intent = intent_data.get("intent", "calm")
            score = intent_data.get("intent_score", 0)
            prediction = intent_data.get("prediction", "")

            from survivalence.detection.intent_predictor import INTENT_DISPLAY
            disp = INTENT_DISPLAY.get(intent, INTENT_DISPLAY["calm"])
            color = disp["color_bgr"]

            x1, y1 = int(det["x1"]), int(det["y1"])
            x2, y2 = int(det["x2"]), int(det["y2"])

            # Intent badge above the detection label
            badge = f"{intent.upper()} {score:.0%}"
            (bw, bh), _ = cv2.getTextSize(badge, font, 0.40, 1)
            badge_y = y1 - 28
            if badge_y < 12:
                badge_y = y2 + 28

            # Pill background
            cv2.rectangle(out, (x1, badge_y - bh - 4),
                         (x1 + bw + 10, badge_y + 4), color, -1)
            cv2.putText(out, badge, (x1 + 5, badge_y),
                       font, 0.40, (0, 0, 0), 1, cv2.LINE_AA)

            # Prediction text below badge for non-calm states
            if prediction and intent != "calm":
                pred_y = badge_y + bh + 12
                cv2.putText(out, prediction, (x1 + 2, pred_y),
                           font, 0.35, color, 1, cv2.LINE_AA)

            # Threat-level side bar (left edge of bbox) for elevated states
            if intent in ("agitated", "threatening"):
                bar_h = int((y2 - y1) * score)
                bar_y_start = y2 - bar_h
                cv2.rectangle(out, (x1 - 5, bar_y_start), (x1 - 1, y2),
                             color, -1)

        return out
