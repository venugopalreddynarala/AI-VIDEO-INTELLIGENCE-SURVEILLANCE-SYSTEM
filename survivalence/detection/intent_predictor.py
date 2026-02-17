"""
Behavioral intent predictor for surveillance feeds.

Combines:
  - Emotion history (from EmotionDetector)
  - Pose / body language analysis (from YOLO-Pose)
  - Movement patterns (velocity, trajectory, direction changes)
  - Temporal behaviour patterns (loitering, pacing, sudden stops)

to predict *what a person is about to do*.

Predicted intent categories (ordered by threat level):
  CALM        — relaxed, normal movement, positive/neutral emotion
  ATTENTIVE   — looking around, alert posture, surprise emotion
  NERVOUS     — fidgeting, pacing, fear/sad emotion chain
  AGITATED    — rapid movement, angry expression, tense posture
  THREATENING — aggressive posture + angry emotion sustained + approach

Each tracked person gets a real-time intent score and a short
human-readable prediction string shown on the dashboard/frame.

Dependencies: numpy only (receives pre-computed emotion + pose data).
"""

from __future__ import annotations

import time
import math
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from survivalence.core.logging import get_logger

logger = get_logger(__name__)

# ── Intent levels (ascending threat) ────────────────────────
INTENT_LEVELS = ["calm", "attentive", "nervous", "agitated", "threatening"]

INTENT_DISPLAY: Dict[str, Dict[str, Any]] = {
    "calm":        {"label": "CALM",        "icon": "🟢", "color_bgr": (0, 200, 0),     "color_css": "#4ade80"},
    "attentive":   {"label": "ATTENTIVE",   "icon": "🔵", "color_bgr": (255, 200, 0),   "color_css": "#60a5fa"},
    "nervous":     {"label": "NERVOUS",     "icon": "🟡", "color_bgr": (0, 255, 255),   "color_css": "#facc15"},
    "agitated":    {"label": "AGITATED",    "icon": "🟠", "color_bgr": (0, 140, 255),   "color_css": "#fb923c"},
    "threatening": {"label": "THREATENING", "icon": "🔴", "color_bgr": (0, 0, 255),     "color_css": "#ef4444"},
}

INTENT_PREDICTIONS: Dict[str, List[str]] = {
    "calm":        ["Normal activity", "No concerns", "Routine movement"],
    "attentive":   ["Scanning the area", "Searching for something", "Appears watchful"],
    "nervous":     ["May be anxious", "Possible distress", "Unsettled behavior"],
    "agitated":    ["Growing aggression", "Escalating behavior", "Could become volatile"],
    "threatening": ["Imminent confrontation", "Hostile approach detected", "Security response needed"],
}

# Emotion → base threat contribution
EMOTION_THREAT_WEIGHT: Dict[str, float] = {
    "angry":    0.85,
    "disgust":  0.40,
    "fear":     0.55,
    "sad":      0.25,
    "surprise": 0.20,
    "happy":    0.00,
    "neutral":  0.05,
}

# How many position samples to keep per track
POSITION_HISTORY_LEN = 30

# How many intent readings to smooth over
INTENT_SMOOTH_LEN = 6


class PersonIntent:
    """Tracks intent state for a single person over time."""

    def __init__(self, track_id: int):
        self.track_id = track_id

        # Position history: (cx, cy, timestamp)
        self.positions: deque = deque(maxlen=POSITION_HISTORY_LEN)

        # Emotion history: list of (emotion_str, confidence)
        self.emotion_history: deque = deque(maxlen=12)

        # Intent score history for smoothing
        self.intent_scores: deque = deque(maxlen=INTENT_SMOOTH_LEN)

        # Derived metrics
        self.avg_velocity: float = 0.0            # pixels/sec
        self.velocity_variance: float = 0.0        # jitter measure
        self.direction_changes: int = 0            # in last N frames
        self.is_stationary: bool = True
        self.stationary_duration: float = 0.0      # seconds standing still
        self.approach_speed: float = 0.0           # closing speed toward camera

        # Pose features
        self.pose_tension: float = 0.0             # 0=relaxed 1=tense
        self.hands_raised: bool = False
        self.head_down: bool = False

        # Final output
        self.intent: str = "calm"
        self.intent_score: float = 0.0             # 0..1
        self.prediction: str = "Normal activity"
        self.last_update: float = time.time()

    # ── Position analysis ────────────────────────────────────
    def update_position(self, cx: float, cy: float) -> None:
        """Add a new center position sample."""
        now = time.time()
        self.positions.append((cx, cy, now))

        if len(self.positions) < 3:
            return

        # Compute velocities
        velocities = []
        for i in range(1, len(self.positions)):
            x0, y0, t0 = self.positions[i - 1]
            x1, y1, t1 = self.positions[i]
            dt = max(t1 - t0, 0.001)
            dist = math.hypot(x1 - x0, y1 - y0)
            velocities.append(dist / dt)

        self.avg_velocity = np.mean(velocities[-8:]) if velocities else 0.0
        self.velocity_variance = np.var(velocities[-8:]) if len(velocities) >= 2 else 0.0

        # Direction changes (angle deltas > 60°)
        changes = 0
        for i in range(2, min(len(self.positions), 12)):
            x0, y0, _ = self.positions[i - 2]
            x1, y1, _ = self.positions[i - 1]
            x2, y2, _ = self.positions[i]
            dx1, dy1 = x1 - x0, y1 - y0
            dx2, dy2 = x2 - x1, y2 - y1
            mag1 = math.hypot(dx1, dy1)
            mag2 = math.hypot(dx2, dy2)
            if mag1 > 2 and mag2 > 2:
                cos_a = (dx1 * dx2 + dy1 * dy2) / (mag1 * mag2)
                cos_a = max(-1.0, min(1.0, cos_a))
                angle = math.degrees(math.acos(cos_a))
                if angle > 60:
                    changes += 1
        self.direction_changes = changes

        # Stationary check
        if len(self.positions) >= 5:
            recent = list(self.positions)[-5:]
            total_dist = sum(
                math.hypot(recent[i][0] - recent[i - 1][0],
                           recent[i][1] - recent[i - 1][1])
                for i in range(1, len(recent))
            )
            if total_dist < 15:  # < 15 px displacement over 5 frames
                if not self.is_stationary:
                    self.is_stationary = True
                    self._stationary_start = now
                self.stationary_duration = now - getattr(self, "_stationary_start", now)
            else:
                self.is_stationary = False
                self.stationary_duration = 0.0

        # Approach speed (positive = getting closer = bbox growing)
        if len(self.positions) >= 4:
            old_bb = self.positions[-4]
            new_bb = self.positions[-1]
            dt2 = max(new_bb[2] - old_bb[2], 0.001)
            # Use Y growth as proxy for approach
            self.approach_speed = (new_bb[1] - old_bb[1]) / dt2

    # ── Pose analysis ────────────────────────────────────────
    def update_pose(self, pose_data: Optional[Dict]) -> None:
        """Analyze pose keypoints for body language cues."""
        if not pose_data:
            return

        kps = pose_data.get("keypoints", [])
        if not kps or len(kps) < 13:
            return

        # YOLO-Pose keypoint indices:
        # 0=nose, 1=l_eye, 2=r_eye, 3=l_ear, 4=r_ear
        # 5=l_shoulder, 6=r_shoulder, 7=l_elbow, 8=r_elbow
        # 9=l_wrist, 10=r_wrist, 11=l_hip, 12=r_hip

        def kp(idx):
            """Get keypoint (x, y, conf)."""
            if idx < len(kps):
                p = kps[idx]
                if isinstance(p, (list, tuple)) and len(p) >= 3:
                    return float(p[0]), float(p[1]), float(p[2])
            return 0.0, 0.0, 0.0

        nose_x, nose_y, nose_c = kp(0)
        l_sh_x, l_sh_y, l_sh_c = kp(5)
        r_sh_x, r_sh_y, r_sh_c = kp(6)
        l_el_x, l_el_y, l_el_c = kp(7)
        r_el_x, r_el_y, r_el_c = kp(8)
        l_wr_x, l_wr_y, l_wr_c = kp(9)
        r_wr_x, r_wr_y, r_wr_c = kp(10)
        l_hp_x, l_hp_y, l_hp_c = kp(11)
        r_hp_x, r_hp_y, r_hp_c = kp(12)

        tension = 0.0
        valid_kps = 0

        # Shoulders raised? (shoulders close to ears → tension)
        if l_sh_c > 0.3 and r_sh_c > 0.3:
            sh_mid_y = (l_sh_y + r_sh_y) / 2
            sh_width = abs(l_sh_x - r_sh_x)
            if sh_width > 0:
                # Compare nose-to-shoulder distance vs shoulder width
                if nose_c > 0.3:
                    head_body_ratio = abs(nose_y - sh_mid_y) / max(sh_width, 1)
                    if head_body_ratio < 0.25:  # Hunched / shoulders up
                        tension += 0.3
                    valid_kps += 1

        # Arms raised above shoulders?
        hands_up = False
        if l_wr_c > 0.3 and l_sh_c > 0.3:
            if l_wr_y < l_sh_y - 20:  # Wrist above shoulder
                hands_up = True
                tension += 0.25
        if r_wr_c > 0.3 and r_sh_c > 0.3:
            if r_wr_y < r_sh_y - 20:
                hands_up = True
                tension += 0.25
        self.hands_raised = hands_up

        # Elbows out wide? (aggressive / defensive stance)
        if l_el_c > 0.3 and l_sh_c > 0.3 and r_el_c > 0.3 and r_sh_c > 0.3:
            elbow_spread = abs(l_el_x - r_el_x)
            shoulder_w = abs(l_sh_x - r_sh_x)
            if shoulder_w > 0 and elbow_spread > shoulder_w * 1.4:
                tension += 0.2

        # Head down / looking at ground
        if nose_c > 0.3 and l_sh_c > 0.3 and r_sh_c > 0.3:
            sh_mid_y2 = (l_sh_y + r_sh_y) / 2
            if nose_y > sh_mid_y2 - 5:  # Nose below or at shoulder level
                self.head_down = True
                tension += 0.1
            else:
                self.head_down = False

        self.pose_tension = min(1.0, tension)

    # ── Emotion analysis ─────────────────────────────────────
    def update_emotion(self, emotion: str, confidence: float) -> None:
        """Record an emotion reading."""
        self.emotion_history.append((emotion, confidence, time.time()))

    # ── Compute final intent ─────────────────────────────────
    def compute_intent(self) -> Dict:
        """Combine all signals into a threat/intent score and prediction.

        Returns a dict suitable for JSON serialization.
        """
        self.last_update = time.time()

        # ── 1) Emotion component (0..1) ──
        emo_score = 0.0
        if self.emotion_history:
            # Weight recent emotions more
            total_w = 0.0
            for i, (emo, conf, _) in enumerate(self.emotion_history):
                w = 1.0 + i * 0.3
                threat = EMOTION_THREAT_WEIGHT.get(emo, 0.05) * conf
                emo_score += threat * w
                total_w += w
            emo_score = emo_score / max(total_w, 1.0)

            # Escalation bonus: sustained negative emotion
            recent_neg = sum(
                1 for emo, conf, _ in list(self.emotion_history)[-6:]
                if emo in ("angry", "fear", "disgust") and conf > 0.35
            )
            if recent_neg >= 4:
                emo_score += 0.15
            if recent_neg >= 6:
                emo_score += 0.10

        # ── 2) Movement component (0..1) ──
        move_score = 0.0

        # Fast erratic movement → higher threat
        if self.avg_velocity > 200:
            move_score += 0.25
        elif self.avg_velocity > 100:
            move_score += 0.10

        # High velocity variance (jerky / unpredictable)
        if self.velocity_variance > 5000:
            move_score += 0.20
        elif self.velocity_variance > 1000:
            move_score += 0.10

        # Many direction changes (pacing / agitation)
        if self.direction_changes >= 4:
            move_score += 0.20
        elif self.direction_changes >= 2:
            move_score += 0.10

        # Approaching camera quickly
        if self.approach_speed > 50:
            move_score += 0.15

        # ── 3) Pose component (0..1) ──
        pose_score = self.pose_tension * 0.7
        if self.hands_raised:
            pose_score += 0.20

        # ── 4) Contextual modifiers ──
        context_score = 0.0

        # Loitering (stationary > 30s) + negative emotion = suspicious
        if self.stationary_duration > 30 and emo_score > 0.25:
            context_score += 0.15

        # Pacing pattern (stationary alternating with movement)
        if self.direction_changes >= 3 and self.avg_velocity < 80:
            context_score += 0.10  # Nervous pacing

        # ── Combine scores ──
        raw_score = (
            emo_score * 0.40
            + move_score * 0.25
            + pose_score * 0.20
            + context_score * 0.15
        )
        raw_score = max(0.0, min(1.0, raw_score))

        # Smooth with history
        self.intent_scores.append(raw_score)
        smoothed = np.mean(list(self.intent_scores))

        # Map to intent level
        if smoothed >= 0.70:
            intent = "threatening"
        elif smoothed >= 0.50:
            intent = "agitated"
        elif smoothed >= 0.30:
            intent = "nervous"
        elif smoothed >= 0.15:
            intent = "attentive"
        else:
            intent = "calm"

        self.intent = intent
        self.intent_score = round(float(smoothed), 3)

        # Generate prediction text
        predictions = INTENT_PREDICTIONS[intent]
        # Pick based on dominant factor
        if emo_score > move_score and emo_score > pose_score:
            pred_idx = 0  # Emotion-driven prediction
        elif move_score > pose_score:
            pred_idx = 1  # Movement-driven
        else:
            pred_idx = min(2, len(predictions) - 1)  # Pose-driven
        self.prediction = predictions[pred_idx]

        return self.to_dict()

    def to_dict(self) -> Dict:
        """Serialize for JSON / WebSocket."""
        disp = INTENT_DISPLAY.get(self.intent, INTENT_DISPLAY["calm"])
        return {
            "track_id": self.track_id,
            "intent": self.intent,
            "intent_score": self.intent_score,
            "prediction": self.prediction,
            "icon": disp["icon"],
            "label": disp["label"],
            "color_css": disp["color_css"],
            # Diagnostic sub-scores
            "velocity": round(self.avg_velocity, 1),
            "direction_changes": self.direction_changes,
            "stationary_sec": round(self.stationary_duration, 1),
            "pose_tension": round(self.pose_tension, 2),
            "hands_raised": self.hands_raised,
        }


class IntentPredictor:
    """Manages intent tracking for all persons across cameras."""

    def __init__(self):
        # camera_id → { track_id → PersonIntent }
        self._states: Dict[str, Dict[int, PersonIntent]] = defaultdict(dict)
        self._inference_count: int = 0
        self._total_ms: float = 0.0

    def predict(
        self,
        camera_id: str,
        detections: List[Dict],
        emotions: List[Dict],
        poses: List[Dict],
    ) -> List[Dict]:
        """Compute intent for all detected persons.

        Args:
            camera_id: Camera identifier.
            detections: Person detections with x1,y1,x2,y2,track_id.
            emotions: Emotion results from EmotionDetector.
            poses: Pose results from YOLO-Pose.

        Returns:
            List of intent dicts, one per detection.
        """
        t0 = time.perf_counter()
        cam_states = self._states[camera_id]

        # Build lookups
        emo_by_tid: Dict[int, Dict] = {}
        for e in emotions:
            emo_by_tid[e.get("track_id", 0)] = e

        pose_by_tid: Dict[int, Dict] = {}
        for p in poses:
            pose_by_tid[p.get("track_id", 0)] = p

        results = []
        person_dets = [d for d in detections if d.get("class") == "person"]

        for det in person_dets:
            tid = det.get("track_id", 0)

            # Get or create state
            if tid not in cam_states:
                cam_states[tid] = PersonIntent(tid)
            state = cam_states[tid]

            # Feed position
            cx = (det["x1"] + det["x2"]) / 2
            cy = (det["y1"] + det["y2"]) / 2
            state.update_position(cx, cy)

            # Feed emotion
            emo = emo_by_tid.get(tid)
            if emo:
                state.update_emotion(
                    emo.get("emotion", "neutral"),
                    emo.get("confidence", 0.0),
                )

            # Feed pose
            pose = pose_by_tid.get(tid)
            state.update_pose(pose)

            # Compute intent
            result = state.compute_intent()
            results.append(result)

        elapsed = (time.perf_counter() - t0) * 1000
        self._inference_count += 1
        self._total_ms += elapsed

        # Cleanup stale
        now = time.time()
        active = {d.get("track_id", 0) for d in person_dets}
        stale = [tid for tid, s in cam_states.items()
                 if tid not in active and now - s.last_update > 20]
        for tid in stale:
            del cam_states[tid]

        return results

    def get_info(self) -> Dict:
        avg = (self._total_ms / self._inference_count
               if self._inference_count > 0 else 0)
        total_tracked = sum(len(v) for v in self._states.values())
        return {
            "active": True,
            "inference_count": self._inference_count,
            "avg_ms": round(avg, 1),
            "tracked_persons": total_tracked,
        }
