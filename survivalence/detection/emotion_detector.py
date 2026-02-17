"""
Facial emotion / expression detector for surveillance feeds.

Uses OpenCV Haar cascade for face detection and a lightweight
ONNX emotion classification model loaded via OpenCV DNN.

If the ONNX model is not available, falls back to a heuristic
analysis based on facial geometry (brow position, mouth shape)
extracted from face landmarks.

Detected emotions: angry, disgust, fear, happy, sad, surprise, neutral

Performance optimizations for CPU:
  - Only analyses person crops (not the full frame)
  - Runs every N frames and caches results per track_id
  - Maintains a smoothed emotion history to avoid flickering
  - Thread-safe for multi-camera pipelines

Emotion severity mapping for the alert engine:
  AGGRESSIVE  -> angry (high conf) — potential threat
  DISTRESSED  -> fear, sad (high conf) — may need assistance
  SUSPICIOUS  -> disgust + context clues
  NORMAL      -> happy, neutral, surprise

Dependencies: OpenCV (cv2) + numpy only — no external ML packages needed.
"""

from __future__ import annotations

import time
import threading
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

from survivalence.core.logging import get_logger

logger = get_logger(__name__)

# ── Emotion categories for surveillance context ──────────────
EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# Map raw emotions → surveillance-relevant behavioral categories
EMOTION_TO_BEHAVIOR: Dict[str, str] = {
    "angry":    "aggressive",
    "disgust":  "suspicious",
    "fear":     "distressed",
    "happy":    "normal",
    "sad":      "distressed",
    "surprise": "alert",
    "neutral":  "normal",
}

# Emotions that should trigger surveillance alerts
ALERT_EMOTIONS = {"angry", "fear", "disgust"}

# Emotion display colors (BGR for OpenCV drawing)
EMOTION_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "angry":    (0, 0, 255),       # red
    "disgust":  (0, 140, 255),     # orange
    "fear":     (0, 255, 255),     # yellow
    "happy":    (0, 255, 0),       # green
    "sad":      (255, 150, 0),     # blue-ish
    "surprise": (255, 0, 255),     # magenta
    "neutral":  (200, 200, 200),   # grey
}

# Emoji-style icons for dashboard display
EMOTION_ICONS: Dict[str, str] = {
    "angry":    "😠",
    "disgust":  "🤢",
    "fear":     "😨",
    "happy":    "😊",
    "sad":      "😢",
    "surprise": "😲",
    "neutral":  "😐",
}

# Min face crop size (pixels) — below this emotions are unreliable
MIN_FACE_WIDTH = 30
MIN_FACE_HEIGHT = 30

# History length for emotion smoothing per track
EMOTION_HISTORY_LEN = 10

# Default confidence threshold for emotion classification
EMOTION_CONF_THRESHOLD = 0.30

# CLAHE parameters for better face detection in varying lighting
CLAHE_CLIP_LIMIT = 2.5
CLAHE_TILE_SIZE = (8, 8)


class EmotionTrackState:
    """Per-person tracked emotion state with smoothing and trend analysis."""

    def __init__(self, track_id: int):
        self.track_id = track_id
        self.history: deque = deque(maxlen=EMOTION_HISTORY_LEN)
        self.last_emotion: str = "neutral"
        self.last_confidence: float = 0.0
        self.last_behavior: str = "normal"
        self.last_all_emotions: Dict[str, float] = {}
        self.last_update: float = time.time()
        self.alert_streak: int = 0  # consecutive frames with alert emotion

        # Trend tracking
        self.emotion_timeline: deque = deque(maxlen=30)  # (emotion, conf, timestamp)
        self.trend: str = "stable"        # rising / falling / stable / escalating
        self.trend_emotion: str = "neutral"  # which emotion is trending
        self.prev_threat_level: float = 0.0
        self.face_detected: bool = False   # was a face found this frame

    def update(self, emotions: Dict[str, float]) -> None:
        """Update with new emotion scores, apply smoothing."""
        self.history.append(emotions)
        self.last_update = time.time()

        # Weighted average over history (recent frames weigh more)
        smoothed: Dict[str, float] = defaultdict(float)
        total_weight = 0.0
        for idx, hist in enumerate(self.history):
            w = 1.0 + idx * 0.5  # newer = heavier
            total_weight += w
            for emo, score in hist.items():
                smoothed[emo] += score * w

        for emo in smoothed:
            smoothed[emo] /= total_weight

        self.last_all_emotions = dict(smoothed)

        # Pick dominant emotion
        if smoothed:
            dominant = max(smoothed, key=smoothed.get)
            self.last_emotion = dominant
            self.last_confidence = smoothed[dominant]
            self.last_behavior = EMOTION_TO_BEHAVIOR.get(dominant, "normal")

            # Record in timeline
            self.emotion_timeline.append(
                (dominant, smoothed[dominant], time.time())
            )

            # Track alert streaks
            if dominant in ALERT_EMOTIONS and smoothed[dominant] > EMOTION_CONF_THRESHOLD:
                self.alert_streak += 1
            else:
                self.alert_streak = max(0, self.alert_streak - 1)

            # Compute trend
            self._compute_trend(smoothed)

    def _compute_trend(self, current_scores: Dict[str, float]) -> None:
        """Analyze emotion trajectory over recent history."""
        if len(self.emotion_timeline) < 4:
            self.trend = "stable"
            return

        # Calculate threat level: weighted sum of negative emotions
        threat_weights = {"angry": 0.9, "fear": 0.6, "disgust": 0.4, "sad": 0.2}
        current_threat = sum(
            current_scores.get(e, 0) * w for e, w in threat_weights.items()
        )

        # Compare to previous
        delta = current_threat - self.prev_threat_level

        # Look at last 6 entries for trend
        recent = list(self.emotion_timeline)[-6:]
        threats = []
        for emo, conf, _ in recent:
            tw = threat_weights.get(emo, 0)
            threats.append(tw * conf)

        if len(threats) >= 3:
            first_half = np.mean(threats[:len(threats) // 2])
            second_half = np.mean(threats[len(threats) // 2:])
            slope = second_half - first_half

            if slope > 0.10:
                self.trend = "escalating"
                # Find which negative emotion is growing fastest
                neg_emos = ["angry", "fear", "disgust"]
                max_growth_emo = "angry"
                max_growth = 0
                for ne in neg_emos:
                    if len(self.history) >= 2:
                        old_val = list(self.history)[0].get(ne, 0)
                        new_val = list(self.history)[-1].get(ne, 0)
                        growth = new_val - old_val
                        if growth > max_growth:
                            max_growth = growth
                            max_growth_emo = ne
                self.trend_emotion = max_growth_emo
            elif slope > 0.03:
                self.trend = "rising"
                self.trend_emotion = self.last_emotion
            elif slope < -0.05:
                self.trend = "falling"
                self.trend_emotion = self.last_emotion
            else:
                self.trend = "stable"
                self.trend_emotion = self.last_emotion
        else:
            self.trend = "stable"
            self.trend_emotion = self.last_emotion

        self.prev_threat_level = current_threat

    def to_dict(self) -> Dict:
        """Serialize for JSON / WebSocket."""
        return {
            "track_id": self.track_id,
            "emotion": self.last_emotion,
            "confidence": round(self.last_confidence, 3),
            "behavior": self.last_behavior,
            "icon": EMOTION_ICONS.get(self.last_emotion, "😐"),
            "all_emotions": {k: round(v, 3) for k, v in self.last_all_emotions.items()},
            "alert_streak": self.alert_streak,
            "trend": self.trend,
            "trend_emotion": self.trend_emotion,
            "face_detected": self.face_detected,
        }


class EmotionDetector:
    """Facial emotion detector using OpenCV Haar cascade + ONNX DNN.

    Uses Haar cascade for face detection within person crops and a
    lightweight ONNX emotion classification model (emotion-ferplus)
    loaded via cv2.dnn for inference.  Zero external ML packages needed.

    If the ONNX model is not available it will be downloaded on first
    load (~35 MB).  If download fails the detector falls back to
    face-detection-only mode (reports 'neutral' for every detected face).
    """

    # The emotion-ferplus-8 ONNX model from the ONNX Model Zoo.
    MODEL_URLS = [
        "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/"
        "emotion_ferplus/model/emotion-ferplus-8.onnx",
        "https://github.com/onnx/models/raw/refs/heads/main/validated/vision/"
        "body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
    ]
    MODEL_DIR = "models"
    MODEL_FILENAME = "emotion-ferplus-8.onnx"

    # emotion-ferplus output order (8 classes)
    FERPLUS_LABELS = [
        "neutral", "happy", "surprise", "sad",
        "angry", "disgust", "fear", "contempt",
    ]
    # Map ferplus labels → our canonical EMOTION_LABELS
    FERPLUS_MAP = {
        "neutral": "neutral", "happy": "happy", "surprise": "surprise",
        "sad": "sad", "angry": "angry", "disgust": "disgust",
        "fear": "fear", "contempt": "disgust",
    }

    def __init__(
        self,
        run_every_n_frames: int = 4,
        confidence_threshold: float = EMOTION_CONF_THRESHOLD,
    ):
        """
        Args:
            run_every_n_frames: Only run emotion inference every N frames
                                (cache results for intermediate frames).
            confidence_threshold: Min confidence to report an emotion.
        """
        self.run_every_n_frames = run_every_n_frames
        self.confidence_threshold = confidence_threshold
        self._face_cascade: Any = None
        self._emotion_net: Any = None
        self._emotion_net_available: bool = False
        self._loaded: bool = False
        self._lock = threading.Lock()
        self._frame_counter: Dict[str, int] = defaultdict(int)
        self._track_states: Dict[str, Dict[int, EmotionTrackState]] = defaultdict(dict)
        self._inference_count: int = 0
        self._total_inference_ms: float = 0.0
        self._load_error: Optional[str] = None

    # ── Model download helper ────────────────────────────────
    def _ensure_model(self) -> Optional[str]:
        """Return local path to the ONNX model, downloading if needed."""
        import os
        base = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        model_dir = os.path.join(base, self.MODEL_DIR)
        model_path = os.path.join(model_dir, self.MODEL_FILENAME)

        if os.path.isfile(model_path):
            return model_path

        os.makedirs(model_dir, exist_ok=True)
        import urllib.request
        for url in self.MODEL_URLS:
            try:
                logger.info("Downloading emotion model …", url=url)
                urllib.request.urlretrieve(url, model_path)
                if os.path.isfile(model_path) and os.path.getsize(model_path) > 1_000:
                    logger.info("Emotion model downloaded", path=model_path)
                    return model_path
            except Exception as exc:
                logger.warning("Download attempt failed", url=url, error=str(exc))
        return None

    # ── Load ─────────────────────────────────────────────────
    def load(self) -> bool:
        """Load face cascades + ONNX emotion model. Returns True on success."""
        if cv2 is None:
            self._load_error = "OpenCV not available"
            return False
        try:
            # 1) Haar cascades for face detection (frontal + profile fallback)
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._face_cascade = cv2.CascadeClassifier(cascade_path)
            if self._face_cascade.empty():
                raise RuntimeError(f"Haar cascade failed to load from {cascade_path}")

            alt_path = cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
            self._face_cascade_alt = cv2.CascadeClassifier(alt_path)

            profile_path = cv2.data.haarcascades + "haarcascade_profileface.xml"
            self._profile_cascade = cv2.CascadeClassifier(profile_path)

            # CLAHE for adaptive histogram equalization
            self._clahe = cv2.createCLAHE(
                clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_SIZE
            )
            logger.info("Face cascades loaded (frontal+alt+profile)")

            # 2) ONNX emotion model
            model_path = self._ensure_model()
            if model_path:
                self._emotion_net = cv2.dnn.readNetFromONNX(model_path)
                self._emotion_net_available = True
                # Warmup
                dummy = np.zeros((1, 1, 64, 64), dtype=np.float32)
                self._emotion_net.setInput(dummy)
                self._emotion_net.forward()
                logger.info("Emotion ONNX model loaded", path=model_path)
            else:
                self._emotion_net_available = False
                logger.warning("ONNX emotion model unavailable — "
                             "face-detection only (emotions default to neutral)")

            self._loaded = True
            backend = "Haar+ONNX" if self._emotion_net_available else "Haar-only"
            logger.info("Emotion detector ready", backend=backend)
            return True
        except Exception as e:
            self._load_error = str(e)
            logger.error("Failed to load emotion detector", error=str(e))
            return False

    def _classify_emotion(self, gray_face: np.ndarray) -> Dict[str, float]:
        """Run the ONNX model on a 64×64 grayscale face crop.

        Returns dict mapping our canonical emotion labels → [0, 1] scores.
        """
        if not self._emotion_net_available or self._emotion_net is None:
            return {"neutral": 1.0}

        # Preprocess: resize → float → normalise → blob shape (1,1,64,64)
        face_resized = cv2.resize(gray_face, (64, 64))
        face_float = face_resized.astype(np.float32) / 255.0
        blob = face_float.reshape(1, 1, 64, 64)

        with self._lock:
            self._emotion_net.setInput(blob)
            raw_out = self._emotion_net.forward()  # shape (1, 8)

        logits = raw_out.flatten()
        # Softmax
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / exp_l.sum()

        # Map ferplus 8-class output → our 7-class labels
        scores: Dict[str, float] = defaultdict(float)
        for idx, label in enumerate(self.FERPLUS_LABELS):
            mapped = self.FERPLUS_MAP.get(label, "neutral")
            scores[mapped] += float(probs[idx])

        return dict(scores)

    def _detect_face_multi(
        self, gray: np.ndarray, crop_w: int, crop_h: int
    ) -> np.ndarray:
        """Try multiple cascades and parameters to find faces reliably."""
        min_face = (max(15, crop_w // 8), max(15, crop_h // 8))

        # Pass 1: Primary cascade, moderate settings
        faces = self._face_cascade.detectMultiScale(
            gray, scaleFactor=1.10, minNeighbors=4,
            minSize=min_face, flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces) > 0:
            return faces

        # Pass 2: Alt cascade (LBP-based, different feature detection)
        if self._face_cascade_alt and not self._face_cascade_alt.empty():
            faces = self._face_cascade_alt.detectMultiScale(
                gray, scaleFactor=1.10, minNeighbors=3,
                minSize=min_face, flags=cv2.CASCADE_SCALE_IMAGE,
            )
            if len(faces) > 0:
                return faces

        # Pass 3: Relaxed primary (lower minNeighbors = more sensitive)
        faces = self._face_cascade.detectMultiScale(
            gray, scaleFactor=1.05, minNeighbors=2,
            minSize=min_face, flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces) > 0:
            return faces

        # Pass 4: Profile cascade (head turned sideways)
        if self._profile_cascade and not self._profile_cascade.empty():
            faces = self._profile_cascade.detectMultiScale(
                gray, scaleFactor=1.10, minNeighbors=3,
                minSize=min_face, flags=cv2.CASCADE_SCALE_IMAGE,
            )
            if len(faces) > 0:
                return faces
            # Try flipped for the other profile
            flipped = cv2.flip(gray, 1)
            faces_f = self._profile_cascade.detectMultiScale(
                flipped, scaleFactor=1.10, minNeighbors=3,
                minSize=min_face, flags=cv2.CASCADE_SCALE_IMAGE,
            )
            if len(faces_f) > 0:
                # Map coordinates back
                w = gray.shape[1]
                faces = np.array([[w - fx - fw, fy, fw, fh]
                                  for fx, fy, fw, fh in faces_f])
                return faces

        return np.array([])

    @staticmethod
    def _face_quality_ok(face_gray: np.ndarray) -> bool:
        """Check if face crop has enough detail for reliable classification."""
        if face_gray.size < 100:
            return False
        # Laplacian variance = focus/sharpness measure
        lap_var = cv2.Laplacian(face_gray, cv2.CV_64F).var()
        # Contrast check (std dev of pixel values)
        std_dev = float(np.std(face_gray))
        return lap_var > 30 and std_dev > 15

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def detect_emotions(
        self,
        frame: np.ndarray,
        person_detections: List[Dict],
        camera_id: str = "default",
    ) -> List[Dict]:
        """Run emotion detection on person crops within the frame.

        Args:
            frame: Full BGR frame from the camera.
            person_detections: List of person detection dicts (must have
                               x1, y1, x2, y2, track_id).
            camera_id: Camera ID for per-camera frame counting / caching.

        Returns:
            List of emotion dicts, one per person, with keys:
              track_id, emotion, confidence, behavior, icon, all_emotions
        """
        if not self._loaded or self._face_cascade is None or cv2 is None:
            # Return cached/default emotions when detector unavailable
            return self._get_cached_emotions(camera_id, person_detections)

        self._frame_counter[camera_id] += 1
        cam_states = self._track_states[camera_id]

        # Only run actual inference every N frames
        should_infer = (self._frame_counter[camera_id] % self.run_every_n_frames == 0)

        if not should_infer:
            return self._get_cached_emotions(camera_id, person_detections)

        t0 = time.perf_counter()
        h_frame, w_frame = frame.shape[:2]
        results = []

        for det in person_detections:
            track_id = det.get("track_id", 0)
            x1, y1 = int(det["x1"]), int(det["y1"])
            x2, y2 = int(det["x2"]), int(det["y2"])

            # Extract upper-body / head crop (top 40% of person bbox)
            head_y2 = y1 + int((y2 - y1) * 0.40)
            # Add some horizontal padding for face visibility
            pad_x = int((x2 - x1) * 0.1)
            crop_x1 = max(0, x1 - pad_x)
            crop_y1 = max(0, y1)
            crop_x2 = min(w_frame, x2 + pad_x)
            crop_y2 = min(h_frame, head_y2)

            crop_w = crop_x2 - crop_x1
            crop_h = crop_y2 - crop_y1

            if crop_w < MIN_FACE_WIDTH or crop_h < MIN_FACE_HEIGHT:
                # Face crop too small — use cached or neutral
                if track_id not in cam_states:
                    cam_states[track_id] = EmotionTrackState(track_id)
                results.append(cam_states[track_id].to_dict())
                continue

            crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]

            # Detect faces with multi-cascade approach
            gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            # CLAHE for better contrast in varying lighting
            gray_enhanced = self._clahe.apply(gray_crop)

            faces = self._detect_face_multi(gray_enhanced, crop_w, crop_h)

            if len(faces) > 0:
                # Pick the largest detected face
                areas = [fw * fh for (_, _, fw, fh) in faces]
                best_idx = int(np.argmax(areas))
                fx, fy, fw, fh = faces[best_idx]
                face_gray = gray_enhanced[fy : fy + fh, fx : fx + fw]

                # Quality check: face must have enough contrast/detail
                if self._face_quality_ok(face_gray):
                    emotion_scores = self._classify_emotion(face_gray)
                else:
                    emotion_scores = {"neutral": 0.6}  # Low quality → default

                if track_id not in cam_states:
                    cam_states[track_id] = EmotionTrackState(track_id)

                cam_states[track_id].update(emotion_scores)
                results.append(cam_states[track_id].to_dict())
            else:
                # No face detected — try full crop as fallback for distant persons
                if crop_h >= 50 and crop_w >= 50:
                    emotion_scores = self._classify_emotion(gray_enhanced)
                    if track_id not in cam_states:
                        cam_states[track_id] = EmotionTrackState(track_id)
                    cam_states[track_id].update(emotion_scores)
                    results.append(cam_states[track_id].to_dict())
                else:
                    if track_id not in cam_states:
                        cam_states[track_id] = EmotionTrackState(track_id)
                    results.append(cam_states[track_id].to_dict())

        elapsed_ms = (time.perf_counter() - t0) * 1000
        self._inference_count += 1
        self._total_inference_ms += elapsed_ms

        # Clean up stale tracks
        now = time.time()
        active_ids = {d.get("track_id", 0) for d in person_detections}
        stale = [tid for tid, st in cam_states.items()
                 if tid not in active_ids and now - st.last_update > 15]
        for tid in stale:
            del cam_states[tid]

        return results

    def _get_cached_emotions(
        self,
        camera_id: str,
        person_detections: List[Dict],
    ) -> List[Dict]:
        """Return cached emotion states for the given persons."""
        cam_states = self._track_states.get(camera_id, {})
        results = []
        for det in person_detections:
            track_id = det.get("track_id", 0)
            if track_id in cam_states:
                results.append(cam_states[track_id].to_dict())
            else:
                # First time seeing this track — default to neutral
                results.append({
                    "track_id": track_id,
                    "emotion": "neutral",
                    "confidence": 0.0,
                    "behavior": "normal",
                    "icon": "😐",
                    "all_emotions": {},
                    "alert_streak": 0,
                })
        return results

    def draw_emotions_on_frame(
        self,
        frame: np.ndarray,
        emotion_results: List[Dict],
        person_detections: List[Dict],
    ) -> np.ndarray:
        """Draw emotion labels and indicators on the frame.

        Adds emotion info below each person's bounding box:
          - Emotion icon + label
          - Confidence bar
          - Behavior state color coding
        """
        if cv2 is None:
            return frame

        out = frame  # Draw directly (caller already copied in draw_on_frame)

        # Build lookup: track_id → emotion data
        emo_lookup = {}
        for emo in emotion_results:
            emo_lookup[emo["track_id"]] = emo

        for det in person_detections:
            track_id = det.get("track_id", 0)
            emo_data = emo_lookup.get(track_id)
            if not emo_data:
                continue

            emotion = emo_data.get("emotion", "neutral")
            conf = emo_data.get("confidence", 0)
            behavior = emo_data.get("behavior", "normal")

            if conf < self.confidence_threshold:
                continue  # Skip very low confidence emotions

            x1, y1 = int(det["x1"]), int(det["y1"])
            x2, y2 = int(det["x2"]), int(det["y2"])
            bw = x2 - x1

            # Emotion color
            emo_color = EMOTION_COLORS_BGR.get(emotion, (200, 200, 200))

            # ── Emotion label below bounding box ──
            emo_label = f"{emotion.upper()} {conf:.0%}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.45
            (lw, lh), baseline = cv2.getTextSize(emo_label, font, font_scale, 1)

            # Background pill
            pill_y = y2 + 5
            cv2.rectangle(out, (x1, pill_y), (x1 + lw + 10, pill_y + lh + 8), emo_color, -1)
            cv2.putText(out, emo_label, (x1 + 5, pill_y + lh + 3),
                       font, font_scale, (0, 0, 0), 1, cv2.LINE_AA)

            # ── Emotion confidence bar ──
            bar_y = pill_y + lh + 12
            bar_max_w = min(bw, 80)
            bar_fill = int(bar_max_w * conf)
            cv2.rectangle(out, (x1, bar_y), (x1 + bar_max_w, bar_y + 3),
                         (60, 60, 60), -1)
            cv2.rectangle(out, (x1, bar_y), (x1 + bar_fill, bar_y + 3),
                         emo_color, -1)

            # ── Behavior indicator (top-right corner of bbox) ──
            if behavior == "aggressive":
                # Red warning triangle
                tri_x = x2 - 18
                tri_y = y1 + 2
                pts = np.array([[tri_x + 8, tri_y], [tri_x, tri_y + 14],
                               [tri_x + 16, tri_y + 14]], np.int32)
                cv2.fillPoly(out, [pts], (0, 0, 255))
                cv2.putText(out, "!", (tri_x + 5, tri_y + 12),
                           font, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            elif behavior == "distressed":
                # Yellow warning dot
                cv2.circle(out, (x2 - 10, y1 + 10), 6, (0, 255, 255), -1)
                cv2.circle(out, (x2 - 10, y1 + 10), 6, (0, 0, 0), 1)
            elif behavior == "suspicious":
                # Orange diamond
                cv2.circle(out, (x2 - 10, y1 + 10), 6, (0, 140, 255), -1)

        return out

    def get_alert_emotions(self, camera_id: str) -> List[Dict]:
        """Get tracked persons with alert-worthy emotions for the alert engine.

        Returns list of track states where the person has shown
        aggressive/distressed behavior for multiple consecutive frames.
        """
        cam_states = self._track_states.get(camera_id, {})
        alerts = []
        for tid, state in cam_states.items():
            if state.alert_streak >= 3 and state.last_emotion in ALERT_EMOTIONS:
                alerts.append(state.to_dict())
        return alerts

    def get_info(self) -> Dict:
        """Return emotion detector metadata."""
        avg_ms = (self._total_inference_ms / self._inference_count
                  if self._inference_count > 0 else 0)
        backend = "Haar+ONNX" if self._emotion_net_available else "Haar-only"
        return {
            "loaded": self._loaded,
            "backend": backend,
            "run_every_n_frames": self.run_every_n_frames,
            "confidence_threshold": self.confidence_threshold,
            "inference_count": self._inference_count,
            "avg_inference_ms": round(avg_ms, 1),
            "tracked_cameras": list(self._track_states.keys()),
            "load_error": self._load_error,
        }


# ── Module-level singleton ──
_emotion_detector: Optional[EmotionDetector] = None


def get_emotion_detector() -> Optional[EmotionDetector]:
    return _emotion_detector


def set_emotion_detector(detector: EmotionDetector) -> None:
    global _emotion_detector
    _emotion_detector = detector
