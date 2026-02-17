"""
Frame streamer — captures frames from camera sources in background threads,
runs YOLOv8 real-time detection, and streams annotated JPEG frames + detection
data to WebSocket clients.

Architecture:
  • One thread per camera source (OpenCV read is blocking)
  • Frames captured → stored in source.latest_frame
  • Async loop:
      1. Grabs latest frame
      2. Runs YOLOv8 inference (real person/object detection)
      3. Draws bounding boxes on the frame
      4. Encodes to JPEG base64 → pushes to /ws/video/{camera_id}
      5. Sends detection JSON → pushes to /ws/stream/{camera_id}
"""

from __future__ import annotations

import asyncio
import base64
import json
import threading
import time
from typing import Any, Dict, List, Optional, Set

import cv2
import numpy as np

from survivalence.core.logging import get_logger
from survivalence.ingestion.sources import (
    CameraSource,
    SourceConfig,
    SourceType,
    create_source,
    encode_frame_jpeg,
)

logger = get_logger(__name__)

# ── Connected WebSocket clients ─────────────────────────────
_video_clients: Dict[str, Set[Any]] = {}    # camera_id → set of WS (JPEG frames)
_detection_clients: Dict[str, Set[Any]] = {} # camera_id → set of WS (detection JSON)

# Latest detection data per camera (for REST polling fallback)
_latest_detections: Dict[str, Dict] = {}  # camera_id → {tracks, count, ...}


class CaptureThread(threading.Thread):
    """Dedicated thread that reads frames from a CameraSource.

    Runs at the source's target FPS. Stores latest frame in the source
    object (thread-safe via lock).
    """

    def __init__(self, source: CameraSource, reconnect: bool = True):
        super().__init__(daemon=True, name=f"capture-{source.camera_id}")
        self.source = source
        self._running = False
        self._reconnect = reconnect

    def run(self) -> None:
        self._running = True
        target_dt = 1.0 / max(self.source.config.fps_target, 1)
        reconnect_attempts = 0
        max_reconnect = self.source.config.max_reconnect

        while self._running:
            # Open or reconnect
            if not self.source.is_connected:
                ok = self.source.open()
                if not ok:
                    reconnect_attempts += 1
                    if reconnect_attempts > max_reconnect:
                        logger.error("Max reconnect attempts reached",
                                     camera_id=self.source.camera_id)
                        break
                    time.sleep(self.source.config.reconnect_interval)
                    continue
                reconnect_attempts = 0

            t0 = time.time()
            frame = self.source.read()
            if frame is None:
                if self._reconnect:
                    logger.warning("Frame read failed, reconnecting",
                                   camera_id=self.source.camera_id)
                    self.source.close()
                    time.sleep(1)
                    continue
                break

            elapsed = time.time() - t0
            sleep_t = target_dt - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)

    def stop(self) -> None:
        self._running = False
        self.source.close()


class FrameStreamer:
    """Manages capture threads for all configured camera sources,
    runs real-time AI detection, and streams results to clients."""

    def __init__(self) -> None:
        self.sources: Dict[str, CameraSource] = {}
        self.threads: Dict[str, CaptureThread] = {}
        self._running = False
        self._stream_task: Optional[asyncio.Task] = None
        self._detector = None  # RealtimeDetector (lazy-loaded)
        self._detector_loading = False

    def add_source(self, config: SourceConfig) -> None:
        """Add a camera source (creates the appropriate provider)."""
        if config.source_type == SourceType.SIMULATED:
            return  # handled by SimulationEngine, not frame streamer
        try:
            source = create_source(config)
            self.sources[config.camera_id] = source
            logger.info("Camera source added",
                       camera_id=config.camera_id,
                       source_type=config.source_type.value)
        except Exception as e:
            logger.error("Failed to create source",
                        camera_id=config.camera_id, error=str(e))

    def _ensure_detector(self) -> None:
        """Lazy-load the YOLOv8s real-time detector + pose model."""
        if self._detector is not None or self._detector_loading:
            return

        self._detector_loading = True
        try:
            from survivalence.detection.realtime_detector import RealtimeDetector
            det = RealtimeDetector(
                model_name="yolov8s.pt",
                pose_model_name="yolov8s-pose.pt",
                confidence=0.45,
                iou_threshold=0.50,
                input_size=640,
                enable_pose=True,
                enable_emotions=True,
            )
            if det.load():
                self._detector = det
                logger.info("Real-time detector loaded (YOLOv8s) for frame streamer")
                # Load pose model
                try:
                    det.load_pose()
                except Exception as e:
                    logger.warning("Pose model failed to load", error=str(e))
                # Load emotion detector
                try:
                    det.load_emotions()
                except Exception as e:
                    logger.warning("Emotion detector failed to load", error=str(e))
                # Load intent predictor
                try:
                    det.load_intent_predictor()
                except Exception as e:
                    logger.warning("Intent predictor failed to load", error=str(e))
            else:
                logger.warning("Real-time detector failed to load, frames will be sent without AI detection")
        except Exception as e:
            logger.warning("Could not load detector", error=str(e))
        finally:
            self._detector_loading = False

    async def start(self) -> None:
        """Start capture threads and the async streaming loop."""
        self._running = True

        # Start capture threads
        for cam_id, source in self.sources.items():
            thread = CaptureThread(source)
            thread.start()
            self.threads[cam_id] = thread
            logger.info("Capture thread started", camera_id=cam_id)

        # Load detector in background thread to avoid blocking startup
        def _load():
            self._ensure_detector()
        threading.Thread(target=_load, daemon=True, name="detector-loader").start()

        # Start async stream loop
        self._stream_task = asyncio.create_task(
            self._stream_loop(), name="frame-streamer"
        )
        logger.info("Frame streamer started", sources=len(self.sources))

    async def stop(self) -> None:
        """Stop all capture threads and the stream loop."""
        self._running = False
        if self._stream_task:
            self._stream_task.cancel()
            try:
                await self._stream_task
            except asyncio.CancelledError:
                pass

        for cam_id, thread in self.threads.items():
            thread.stop()
            thread.join(timeout=3)
            logger.info("Capture thread stopped", camera_id=cam_id)

        self.sources.clear()
        self.threads.clear()
        logger.info("Frame streamer stopped")

    async def _stream_loop(self) -> None:
        """Continuously: grab frame → detect → pose → draw → encode → push → alert."""
        dt = 1.0 / 10  # ~10 FPS stream rate (balance between speed and CPU load)
        pose_counter = 0  # Run pose every N frames to save CPU

        while self._running:
            for cam_id, source in list(self.sources.items()):
                frame = source.latest_frame
                if frame is None:
                    continue
                if source.frame_age > 2.0:
                    continue  # stale frame

                video_clients = _video_clients.get(cam_id, set())
                det_clients = _detection_clients.get(cam_id, set())

                # Always run detection/alerts/recording even without WS clients
                # (surveillance system must detect events whether anyone is watching or not)

                # ── Run real AI detection ────────────────────
                detections = []
                poses = []
                emotions = []
                intents = []
                annotated_frame = frame

                if self._detector and self._detector.is_loaded:
                    try:
                        # Run detection in executor to avoid blocking event loop
                        loop = asyncio.get_event_loop()
                        detections = await loop.run_in_executor(
                            None, self._detector.detect, frame, cam_id
                        )

                        # Run pose estimation every 3rd frame (CPU optimization)
                        pose_counter += 1
                        if self._detector.is_pose_loaded and pose_counter % 3 == 0:
                            try:
                                poses = await loop.run_in_executor(
                                    None, self._detector.detect_pose, frame, cam_id
                                )
                            except Exception:
                                poses = []

                        # Run emotion detection on person crops
                        if self._detector.is_emotion_loaded:
                            try:
                                emotions = await loop.run_in_executor(
                                    None, self._detector.detect_emotions, frame, detections, cam_id
                                )
                            except Exception:
                                emotions = []

                        # Run intent prediction (combines emotions + poses + movement)
                        if self._detector.is_intent_loaded:
                            try:
                                intents = await loop.run_in_executor(
                                    None, self._detector.predict_intent, cam_id, detections, emotions, poses
                                )
                            except Exception:
                                intents = []

                        # Draw bounding boxes + pose + emotions + intent on the frame
                        annotated_frame = await loop.run_in_executor(
                            None, self._detector.draw_on_frame, frame, detections, poses, emotions, intents
                        )
                    except Exception as e:
                        logger.error("Detection error", camera_id=cam_id, error=str(e))
                        annotated_frame = frame

                # ── Feed detections to alert engine ──
                if detections:
                    try:
                        from survivalence.detection.alert_engine import get_alert_engine
                        alert_engine = get_alert_engine()
                        if alert_engine:
                            await alert_engine.process_detections(
                                cam_id, detections, poses,
                                frame_shape=(frame.shape[1], frame.shape[0]),
                                emotions=emotions,
                                intents=intents,
                            )
                    except Exception:
                        pass  # alert engine may not be initialized yet

                # ── Store latest detections for REST polling ──
                # Convert detections to dashboard-compatible format
                tracks_for_ws = []
                for det in detections:
                    track_data = {
                        "track_id": det.get("track_id", 0),
                        "x": det.get("x", 0),
                        "y": det.get("y", 0),
                        "w": det.get("w", 0),
                        "h": det.get("h", 0),
                        "class": det.get("class", "person"),
                        "confidence": det.get("confidence", 0),
                        "color_idx": det.get("color_idx", 0),
                    }
                    tracks_for_ws.append(track_data)

                # Include pose data in WebSocket payload
                pose_data = []
                for pose in poses:
                    kps = pose.get("keypoints", [])
                    if len(kps) >= 17:
                        pose_data.append({
                            "keypoints": kps,
                            "confidence": pose.get("confidence", 0),
                        })

                # Include emotion data in WebSocket payload
                emotion_data = []
                for emo in emotions:
                    emotion_data.append({
                        "track_id": emo.get("track_id", 0),
                        "emotion": emo.get("emotion", "neutral"),
                        "confidence": emo.get("confidence", 0),
                        "behavior": emo.get("behavior", "normal"),
                        "icon": emo.get("icon", "😐"),
                        "alert_streak": emo.get("alert_streak", 0),                        "trend": emo.get("trend", "stable"),
                        "trend_emotion": emo.get("trend_emotion", "neutral"),
                    })

                # Include intent prediction data in WebSocket payload
                intent_data = []
                for intent in intents:
                    intent_data.append({
                        "track_id": intent.get("track_id", 0),
                        "intent": intent.get("intent", "calm"),
                        "intent_score": intent.get("intent_score", 0),
                        "prediction": intent.get("prediction", ""),
                        "icon": intent.get("icon", "\U0001f7e2"),
                        "label": intent.get("label", "CALM"),
                        "color_css": intent.get("color_css", "#4ade80"),
                        "velocity": intent.get("velocity", 0),
                        "pose_tension": intent.get("pose_tension", 0),
                        "hands_raised": intent.get("hands_raised", False),                    })

                detection_payload = {
                    "camera_id": cam_id,
                    "tracks": tracks_for_ws,
                    "poses": pose_data,
                    "emotions": emotion_data,
                    "intents": intent_data,
                    "count": len(tracks_for_ws),
                    "persons": sum(1 for d in tracks_for_ws if d.get("class") == "person"),
                    "fps": 10.0,
                    "latency_ms": (self._detector._total_inference_ms / max(self._detector._inference_count, 1)) if self._detector else 0,
                    "ai_active": self._detector is not None and self._detector.is_loaded,
                    "emotion_active": self._detector is not None and self._detector.is_emotion_loaded,
                    "intent_active": self._detector is not None and self._detector.is_intent_loaded,
                    "timestamp": time.time(),
                }
                _latest_detections[cam_id] = detection_payload

                # ── Send detection JSON via /ws/stream/{camera_id} ──
                if det_clients and tracks_for_ws:
                    det_json = json.dumps(detection_payload)
                    dead = set()
                    for ws in det_clients:
                        try:
                            await ws.send_text(det_json)
                        except Exception:
                            dead.add(ws)
                    det_clients.difference_update(dead)

                # ── Encode annotated frame → JPEG → push to video clients ──
                if video_clients:
                    try:
                        jpg_bytes = encode_frame_jpeg(annotated_frame, quality=70)
                        b64 = base64.b64encode(jpg_bytes).decode("ascii")
                    except Exception:
                        continue

                    dead = set()
                    for ws in video_clients:
                        try:
                            await ws.send_text(b64)
                        except Exception:
                            dead.add(ws)
                    video_clients.difference_update(dead)

                # ── Feed frame to recording engine ──
                try:
                    from survivalence.detection.recorder import get_recorder
                    recorder = get_recorder()
                    if recorder:
                        recorder.feed_frame(cam_id, frame)
                except Exception:
                    pass

            await asyncio.sleep(dt)

    def has_real_source(self, camera_id: str) -> bool:
        """Check if a camera has a real (non-simulated) video source."""
        return camera_id in self.sources and self.sources[camera_id].is_connected

    def remove_source(self, camera_id: str) -> bool:
        """Remove a camera source and stop its capture thread."""
        thread = self.threads.pop(camera_id, None)
        if thread:
            thread.stop()
            try:
                thread.join(timeout=3)
            except Exception:
                pass

        source = self.sources.pop(camera_id, None)
        if source:
            try:
                source.close()
            except Exception:
                pass
            logger.info("Source removed", camera_id=camera_id)
            return True
        return False

    def get_status(self) -> Dict[str, Any]:
        """Return status of all camera sources."""
        result = {}
        for cam_id, src in self.sources.items():
            result[cam_id] = {
                "connected": src.is_connected,
                "source_type": src.config.source_type.value,
                "error": src.last_error,
                "frame_age": round(src.frame_age, 2) if src.frame_age < 9999 else None,
                "read_count": src._read_count,
            }
            # Add detection info
            if cam_id in _latest_detections:
                det = _latest_detections[cam_id]
                result[cam_id]["persons"] = det.get("persons", 0)
                result[cam_id]["total_detections"] = det.get("count", 0)
                result[cam_id]["ai_active"] = det.get("ai_active", False)
        return result

    def get_latest_detections(self, camera_id: str) -> Optional[Dict]:
        """Get latest detection data for a camera (REST polling fallback)."""
        return _latest_detections.get(camera_id)
