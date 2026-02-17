"""
Video source abstraction layer.

Design Decision:
    Each source runs in its own thread for I/O isolation. Frames are pushed
    into a bounded asyncio queue so the processing pipeline can consume them
    asynchronously without blocking on network I/O. Reconnection logic is
    built into each source with exponential backoff.
"""

from __future__ import annotations

import abc
import threading
import time
from collections import deque
from typing import Optional, Tuple

try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np

from survivalence.core.config import SourceConfig
from survivalence.core.logging import get_logger
from survivalence.core.models import FramePacket

logger = get_logger(__name__)


class VideoSource(abc.ABC):
    """Abstract base class for all video sources."""

    def __init__(self, config: SourceConfig) -> None:
        self.config = config
        self.camera_id = config.id
        self.name = config.name
        self.target_fps = config.fps_target
        self.resolution = config.resolution
        self._running = False
        self._frame_idx = 0
        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._buffer: deque[FramePacket] = deque(maxlen=64)

    @abc.abstractmethod
    def _create_capture(self) -> cv2.VideoCapture:
        """Create the OpenCV VideoCapture for this source type."""
        ...

    def open(self) -> bool:
        """Open the video source and verify it's readable."""
        try:
            self._cap = self._create_capture()
            if self._cap is None or not self._cap.isOpened():
                logger.error("Failed to open source", camera_id=self.camera_id,
                             uri=self.config.uri)
                return False

            # Set resolution if supported
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])

            logger.info("Video source opened", camera_id=self.camera_id,
                        name=self.name, uri=self.config.uri)
            return True
        except Exception as e:
            logger.error("Error opening source", camera_id=self.camera_id, error=str(e))
            return False

    def read(self) -> Optional[FramePacket]:
        """Read a single frame, returning a FramePacket or None."""
        if self._cap is None or not self._cap.isOpened():
            return None

        with self._lock:
            ret, frame = self._cap.read()

        if not ret or frame is None:
            return None

        # Resize if needed
        h, w = frame.shape[:2]
        target_w, target_h = self.resolution
        if (w, h) != (target_w, target_h) and target_w > 0 and target_h > 0:
            frame = cv2.resize(frame, (target_w, target_h))

        self._frame_idx += 1

        packet = FramePacket(
            frame=frame,
            frame_idx=self._frame_idx,
            timestamp=time.time(),
            camera_id=self.camera_id,
            resolution=(frame.shape[1], frame.shape[0]),
        )
        return packet

    def read_into_buffer(self) -> None:
        """Read frame and store in internal ring buffer."""
        packet = self.read()
        if packet is not None:
            self._buffer.append(packet)

    def get_latest(self) -> Optional[FramePacket]:
        """Get latest frame from buffer without blocking."""
        if self._buffer:
            return self._buffer[-1]
        return None

    def get_buffered(self) -> Optional[FramePacket]:
        """Pop oldest frame from buffer (FIFO)."""
        if self._buffer:
            return self._buffer.popleft()
        return None

    @property
    def buffer_size(self) -> int:
        return len(self._buffer)

    def release(self) -> None:
        """Release the video capture resource."""
        self._running = False
        if self._cap is not None:
            with self._lock:
                self._cap.release()
            self._cap = None
        logger.info("Video source released", camera_id=self.camera_id)

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()


class RTSPSource(VideoSource):
    """RTSP/IP camera source with reconnection support."""

    def _create_capture(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.config.uri, cv2.CAP_FFMPEG)
        # Reduce RTSP latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def reconnect(self, max_attempts: int = 10, interval: int = 5) -> bool:
        """Attempt to reconnect with exponential backoff."""
        for attempt in range(1, max_attempts + 1):
            logger.warning("Reconnecting...", camera_id=self.camera_id,
                           attempt=attempt, max=max_attempts)
            self.release()
            time.sleep(min(interval * attempt, 60))
            if self.open():
                logger.info("Reconnected", camera_id=self.camera_id)
                return True
        logger.error("Reconnection failed", camera_id=self.camera_id)
        return False


class FileSource(VideoSource):
    """Video file source (MP4, AVI, etc.)."""

    def _create_capture(self) -> cv2.VideoCapture:
        return cv2.VideoCapture(self.config.uri)

    @property
    def total_frames(self) -> int:
        if self._cap:
            return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return 0

    @property
    def source_fps(self) -> float:
        if self._cap:
            return self._cap.get(cv2.CAP_PROP_FPS)
        return 0.0


class WebcamSource(VideoSource):
    """Local webcam source."""

    def _create_capture(self) -> cv2.VideoCapture:
        device_id = int(self.config.uri) if self.config.uri.isdigit() else 0
        return cv2.VideoCapture(device_id)


def create_source(config: SourceConfig) -> VideoSource:
    """Factory function to create the appropriate source type."""
    source_map = {
        "rtsp": RTSPSource,
        "file": FileSource,
        "webcam": WebcamSource,
    }
    cls = source_map.get(config.type)
    if cls is None:
        raise ValueError(f"Unknown source type: {config.type}")
    return cls(config)
