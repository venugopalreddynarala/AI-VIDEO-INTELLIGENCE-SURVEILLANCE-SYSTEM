"""
Video recording engine for surveillance events.

Records video clips when alerts are triggered. Maintains a rolling
frame buffer per camera so that pre-event footage is captured.

Features:
  • Rolling frame buffer (keeps last N seconds in memory)
  • Alert-triggered recording (saves pre + post event footage)
  • Automatic clip encoding to MP4/MJPEG
  • REST API for listing/downloading recorded clips
  • Automatic cleanup of old recordings (retention policy)
"""

from __future__ import annotations

import asyncio
import os
import time
import threading
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import cv2
except ImportError:
    cv2 = None

import numpy as np

from survivalence.core.logging import get_logger

logger = get_logger(__name__)

# ── Singleton ─────────────────────────────────────────────────
_recorder: Optional["VideoRecorder"] = None


def get_recorder() -> Optional["VideoRecorder"]:
    return _recorder


def set_recorder(recorder: "VideoRecorder") -> None:
    global _recorder
    _recorder = recorder


# ── Frame buffer ──────────────────────────────────────────────

class FrameBuffer:
    """Thread-safe rolling buffer of video frames for a camera."""

    def __init__(self, max_seconds: float = 15.0, fps: float = 10.0):
        self.max_frames = int(max_seconds * fps)
        self.fps = fps
        self._frames: deque = deque(maxlen=self.max_frames)
        self._lock = threading.Lock()

    def add_frame(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frames.append((time.time(), frame.copy()))

    def get_frames(self, seconds: Optional[float] = None) -> List[Tuple[float, np.ndarray]]:
        """Get buffered frames, optionally limited to last N seconds."""
        with self._lock:
            if seconds is None:
                return list(self._frames)
            now = time.time()
            return [(t, f) for t, f in self._frames if now - t <= seconds]

    @property
    def count(self) -> int:
        return len(self._frames)


# ── Recording session ────────────────────────────────────────

class RecordingSession:
    """An active recording session for a camera."""

    def __init__(
        self,
        camera_id: str,
        alert_id: str,
        output_path: str,
        pre_seconds: float = 5.0,
        post_seconds: float = 10.0,
        fps: float = 10.0,
    ):
        self.camera_id = camera_id
        self.alert_id = alert_id
        self.output_path = output_path
        self.pre_seconds = pre_seconds
        self.post_seconds = post_seconds
        self.fps = fps
        self.start_time = time.time()
        self.end_time = self.start_time + post_seconds
        self.frames: List[np.ndarray] = []
        self._finished = False

    @property
    def is_expired(self) -> bool:
        return time.time() > self.end_time

    @property
    def is_finished(self) -> bool:
        return self._finished

    def add_frame(self, frame: np.ndarray) -> None:
        if not self._finished and not self.is_expired:
            self.frames.append(frame.copy())

    def save(self, pre_frames: List[Tuple[float, np.ndarray]]) -> Optional[str]:
        """Encode and save the recording to disk."""
        if cv2 is None:
            logger.warning("OpenCV not available, cannot save recording")
            return None

        self._finished = True

        # Combine pre-event frames + active recording frames
        all_frames = [f for _, f in pre_frames] + self.frames

        if not all_frames:
            logger.warning("No frames to save", camera_id=self.camera_id)
            return None

        try:
            # Determine frame size
            h, w = all_frames[0].shape[:2]

            # Ensure output directory exists
            os.makedirs(os.path.dirname(self.output_path), exist_ok=True)

            # Use MJPEG codec (widely compatible, no extra codecs needed)
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, (w, h))

            if not writer.isOpened():
                # Fallback to mp4v
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(
                    self.output_path.replace('.avi', '.mp4'),
                    fourcc, self.fps, (w, h)
                )

            for frame in all_frames:
                if frame.shape[:2] == (h, w):
                    writer.write(frame)

            writer.release()

            duration = len(all_frames) / max(self.fps, 1)
            logger.info("Recording saved",
                       path=self.output_path,
                       frames=len(all_frames),
                       duration=f"{duration:.1f}s",
                       camera_id=self.camera_id,
                       alert_id=self.alert_id)

            return self.output_path

        except Exception as e:
            logger.error("Failed to save recording",
                        camera_id=self.camera_id, error=str(e))
            return None


# ── Video Recorder ────────────────────────────────────────────

class VideoRecorder:
    """Manages rolling frame buffers and alert-triggered recordings.

    Usage:
        recorder = VideoRecorder(clips_dir="./data/clips")
        recorder.feed_frame(camera_id, frame)  # called every frame
        recorder.start_recording(camera_id, alert_id, duration=15)

    Automatically saves clips with pre-event context.
    """

    def __init__(
        self,
        clips_dir: str = "./data/clips",
        buffer_seconds: float = 15.0,
        default_fps: float = 10.0,
        retention_days: int = 30,
        max_storage_mb: int = 5000,
    ):
        self.clips_dir = clips_dir
        self.buffer_seconds = buffer_seconds
        self.default_fps = default_fps
        self.retention_days = retention_days
        self.max_storage_mb = max_storage_mb

        self._buffers: Dict[str, FrameBuffer] = {}
        self._active_recordings: Dict[str, List[RecordingSession]] = defaultdict(list)
        self._completed_clips: List[Dict] = []
        self._lock = threading.Lock()

        # Ensure clips directory exists
        os.makedirs(clips_dir, exist_ok=True)

        logger.info("VideoRecorder initialized",
                    clips_dir=clips_dir,
                    buffer_seconds=buffer_seconds)

    def feed_frame(self, camera_id: str, frame: np.ndarray) -> None:
        """Feed a frame to the rolling buffer and any active recordings."""
        # Ensure buffer exists
        if camera_id not in self._buffers:
            self._buffers[camera_id] = FrameBuffer(
                max_seconds=self.buffer_seconds,
                fps=self.default_fps,
            )

        self._buffers[camera_id].add_frame(frame)

        # Feed to active recordings
        recordings = self._active_recordings.get(camera_id, [])
        expired = []
        for session in recordings:
            if session.is_expired and not session.is_finished:
                # Save the recording in a background thread
                pre_frames = self._buffers[camera_id].get_frames(
                    seconds=session.pre_seconds
                )
                saved = self._save_session(session, pre_frames)
                expired.append(session)
            elif not session.is_expired:
                session.add_frame(frame)

        # Remove expired sessions
        for session in expired:
            try:
                recordings.remove(session)
            except ValueError:
                pass

    def start_recording(
        self,
        camera_id: str,
        alert_id: str,
        duration: float = 15.0,
        pre_seconds: float = 5.0,
    ) -> Optional[str]:
        """Start a recording for the given camera, triggered by an alert.

        Returns the expected output file path.
        """
        # Generate output filename
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{camera_id}_{ts}_{alert_id[:8]}.avi"
        output_path = os.path.join(self.clips_dir, camera_id, filename)

        session = RecordingSession(
            camera_id=camera_id,
            alert_id=alert_id,
            output_path=output_path,
            pre_seconds=pre_seconds,
            post_seconds=duration,
            fps=self.default_fps,
        )

        with self._lock:
            self._active_recordings[camera_id].append(session)

        logger.info("Recording started",
                    camera_id=camera_id,
                    alert_id=alert_id[:8],
                    duration=f"{duration}s",
                    output=output_path)

        return output_path

    def _save_session(
        self,
        session: RecordingSession,
        pre_frames: List[Tuple[float, np.ndarray]],
    ) -> Optional[str]:
        """Save a recording session to disk (called from feed_frame)."""
        path = session.save(pre_frames)
        if path and os.path.exists(path):
            clip_info = {
                "clip_id": str(uuid.uuid4()),
                "camera_id": session.camera_id,
                "alert_id": session.alert_id,
                "path": path,
                "filename": os.path.basename(path),
                "duration": len(session.frames) / max(session.fps, 1),
                "frames": len(session.frames) + len(pre_frames),
                "size_bytes": os.path.getsize(path),
                "created_at": datetime.now(timezone.utc).isoformat(),
                "timestamp": session.start_time,
            }
            self._completed_clips.append(clip_info)
            # Keep max 500 clip records in memory
            if len(self._completed_clips) > 500:
                self._completed_clips = self._completed_clips[-500:]
            return path
        return None

    def list_clips(
        self,
        camera_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict]:
        """List recorded clips, optionally filtered by camera."""
        clips = self._completed_clips
        if camera_id:
            clips = [c for c in clips if c["camera_id"] == camera_id]
        # Also scan filesystem for clips not in memory
        self._scan_clips_dir()
        if camera_id:
            clips = [c for c in self._completed_clips if c["camera_id"] == camera_id]
        else:
            clips = list(self._completed_clips)
        return sorted(clips, key=lambda c: c.get("created_at", ""), reverse=True)[:limit]

    def _scan_clips_dir(self) -> None:
        """Scan clips directory and add any clips not already tracked."""
        known_paths = {c["path"] for c in self._completed_clips}
        clips_path = Path(self.clips_dir)
        if not clips_path.exists():
            return

        for cam_dir in clips_path.iterdir():
            if not cam_dir.is_dir():
                continue
            for clip_file in cam_dir.glob("*.avi"):
                if str(clip_file) in known_paths:
                    continue
                try:
                    stat = clip_file.stat()
                    self._completed_clips.append({
                        "clip_id": str(uuid.uuid4()),
                        "camera_id": cam_dir.name,
                        "alert_id": "",
                        "path": str(clip_file),
                        "filename": clip_file.name,
                        "duration": 0,
                        "frames": 0,
                        "size_bytes": stat.st_size,
                        "created_at": datetime.fromtimestamp(
                            stat.st_ctime, tz=timezone.utc
                        ).isoformat(),
                        "timestamp": stat.st_ctime,
                    })
                except Exception:
                    pass
            # Also check for .mp4 files
            for clip_file in cam_dir.glob("*.mp4"):
                if str(clip_file) in known_paths:
                    continue
                try:
                    stat = clip_file.stat()
                    self._completed_clips.append({
                        "clip_id": str(uuid.uuid4()),
                        "camera_id": cam_dir.name,
                        "alert_id": "",
                        "path": str(clip_file),
                        "filename": clip_file.name,
                        "duration": 0,
                        "frames": 0,
                        "size_bytes": stat.st_size,
                        "created_at": datetime.fromtimestamp(
                            stat.st_ctime, tz=timezone.utc
                        ).isoformat(),
                        "timestamp": stat.st_ctime,
                    })
                except Exception:
                    pass

    def cleanup_old_clips(self) -> int:
        """Remove clips older than retention period. Returns count removed."""
        removed = 0
        cutoff = time.time() - (self.retention_days * 86400)
        clips_path = Path(self.clips_dir)
        if not clips_path.exists():
            return 0

        for cam_dir in clips_path.iterdir():
            if not cam_dir.is_dir():
                continue
            for clip_file in cam_dir.iterdir():
                if clip_file.suffix in ('.avi', '.mp4'):
                    try:
                        if clip_file.stat().st_ctime < cutoff:
                            clip_file.unlink()
                            removed += 1
                    except Exception:
                        pass

        if removed:
            logger.info("Old clips cleaned up", count=removed)
        return removed

    def get_stats(self) -> Dict:
        """Return recorder statistics."""
        total_size = 0
        clip_count = 0
        clips_path = Path(self.clips_dir)
        if clips_path.exists():
            for f in clips_path.rglob("*"):
                if f.is_file() and f.suffix in ('.avi', '.mp4'):
                    total_size += f.stat().st_size
                    clip_count += 1

        active_recordings = sum(
            len(sessions) for sessions in self._active_recordings.values()
        )

        return {
            "clips_dir": self.clips_dir,
            "total_clips": clip_count,
            "total_size_mb": round(total_size / (1024 * 1024), 1),
            "buffer_cameras": list(self._buffers.keys()),
            "active_recordings": active_recordings,
            "retention_days": self.retention_days,
            "max_storage_mb": self.max_storage_mb,
        }
