"""
Camera source providers for Survivalence.

Supports multiple source types:
  • RTSP  — IP cameras, commercial cloud platforms (Verkada, Eagle Eye, etc.)
  • Webcam — USB / built-in cameras
  • File   — pre-recorded surveillance video (loops for demo)
  • MJPEG  — HTTP MJPEG streams
  • HLS    — HTTP Live Streaming (via OpenCV)
  • URL    — any OpenCV-compatible URL
  • Cloud  — commercial platform API (Verkada, Eagle Eye, Rhombus, Angelcam)

All sources produce BGR numpy frames via a unified interface, consumed
by the frame-streamer service that encodes & pushes to the dashboard.
"""

from __future__ import annotations

import asyncio
import base64
import time
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from survivalence.core.logging import get_logger

logger = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════
# Source types
# ═══════════════════════════════════════════════════════════════

class SourceType(str, Enum):
    RTSP = "rtsp"
    WEBCAM = "webcam"
    FILE = "file"
    MJPEG = "mjpeg"
    HLS = "hls"
    URL = "url"
    CLOUD = "cloud"
    SIMULATED = "simulated"


@dataclass
class SourceConfig:
    """Configuration for a single camera source."""
    camera_id: str
    name: str = ""
    source_type: SourceType = SourceType.SIMULATED
    uri: str = ""                   # RTSP URL, file path, webcam index, etc.
    fps_target: int = 15
    resolution: Tuple[int, int] = (640, 360)
    enabled: bool = True
    # Cloud platform fields
    api_key: str = ""
    api_secret: str = ""
    platform: str = ""              # "verkada", "eagle_eye", "rhombus", "angelcam"
    # Reconnection
    reconnect_interval: float = 5.0
    max_reconnect: int = 10
    # Extra params
    extra: Dict[str, Any] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════
# Abstract base
# ═══════════════════════════════════════════════════════════════

class CameraSource(ABC):
    """Abstract camera source — produces BGR frames."""

    def __init__(self, config: SourceConfig):
        self.config = config
        self.camera_id = config.camera_id
        self.name = config.name or config.camera_id
        self._running = False
        self._frame: Optional[np.ndarray] = None
        self._frame_time: float = 0
        self._lock = threading.Lock()
        self._read_count = 0
        self._error: Optional[str] = None
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def last_error(self) -> Optional[str]:
        return self._error

    @property
    def latest_frame(self) -> Optional[np.ndarray]:
        """Thread-safe latest frame getter."""
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    @property
    def frame_age(self) -> float:
        """Seconds since last frame was captured."""
        if self._frame_time == 0:
            return float('inf')
        return time.time() - self._frame_time

    @abstractmethod
    def open(self) -> bool:
        """Open the source. Returns True on success."""
        ...

    @abstractmethod
    def read(self) -> Optional[np.ndarray]:
        """Read next frame (blocking). Returns BGR numpy array or None."""
        ...

    @abstractmethod
    def close(self) -> None:
        """Release resources."""
        ...

    def _store_frame(self, frame: np.ndarray) -> None:
        """Thread-safe frame update."""
        with self._lock:
            self._frame = frame
            self._frame_time = time.time()
            self._read_count += 1


# ═══════════════════════════════════════════════════════════════
# OpenCV-based source (RTSP, Webcam, File, URL, HLS)
# ═══════════════════════════════════════════════════════════════

class OpenCVSource(CameraSource):
    """Reads frames from any OpenCV-compatible source (RTSP, webcam, file, URL)."""

    def __init__(self, config: SourceConfig):
        super().__init__(config)
        self._cap: Optional[cv2.VideoCapture] = None
        self._is_file = config.source_type == SourceType.FILE

    def _get_cv_target(self) -> Any:
        """Return the OpenCV capture target (int for webcam, str for others)."""
        st = self.config.source_type
        if st == SourceType.WEBCAM:
            try:
                return int(self.config.uri)
            except (ValueError, TypeError):
                return 0  # default webcam
        return self.config.uri

    def open(self) -> bool:
        target = self._get_cv_target()
        logger.info("Opening camera source",
                     camera_id=self.camera_id,
                     source_type=self.config.source_type.value,
                     target=str(target))
        try:
            cap = cv2.VideoCapture(target)
            # Set RTSP-specific options
            if self.config.source_type == SourceType.RTSP:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                self._error = f"Failed to open {self.config.source_type.value}: {target}"
                logger.warning(self._error, camera_id=self.camera_id)
                return False

            # Set resolution if specified
            w, h = self.config.resolution
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

            self._cap = cap
            self._connected = True
            self._error = None
            logger.info("Camera source opened",
                       camera_id=self.camera_id,
                       resolution=f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}",
                       fps=cap.get(cv2.CAP_PROP_FPS))
            return True
        except Exception as e:
            self._error = str(e)
            logger.error("Failed to open source", camera_id=self.camera_id, error=str(e))
            return False

    def read(self) -> Optional[np.ndarray]:
        if self._cap is None or not self._cap.isOpened():
            return None
        ret, frame = self._cap.read()
        if not ret:
            if self._is_file:
                # Loop video files
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self._cap.read()
                if not ret:
                    return None
            else:
                self._connected = False
                return None

        # Resize to target resolution
        w, h = self.config.resolution
        if frame.shape[1] != w or frame.shape[0] != h:
            frame = cv2.resize(frame, (w, h))

        self._store_frame(frame)
        return frame

    def close(self) -> None:
        if self._cap:
            self._cap.release()
            self._cap = None
        self._connected = False
        logger.info("Camera source closed", camera_id=self.camera_id)


# ═══════════════════════════════════════════════════════════════
# MJPEG HTTP source
# ═══════════════════════════════════════════════════════════════

class MJPEGSource(CameraSource):
    """Reads frames from an HTTP MJPEG stream."""

    def __init__(self, config: SourceConfig):
        super().__init__(config)
        self._cap: Optional[cv2.VideoCapture] = None

    def open(self) -> bool:
        try:
            self._cap = cv2.VideoCapture(self.config.uri)
            if self._cap.isOpened():
                self._connected = True
                return True
            self._error = f"Cannot open MJPEG stream: {self.config.uri}"
            return False
        except Exception as e:
            self._error = str(e)
            return False

    def read(self) -> Optional[np.ndarray]:
        if not self._cap or not self._cap.isOpened():
            return None
        ret, frame = self._cap.read()
        if not ret:
            self._connected = False
            return None
        w, h = self.config.resolution
        if frame.shape[1] != w or frame.shape[0] != h:
            frame = cv2.resize(frame, (w, h))
        self._store_frame(frame)
        return frame

    def close(self) -> None:
        if self._cap:
            self._cap.release()
        self._connected = False


# ═══════════════════════════════════════════════════════════════
# Cloud Platform Provider (stub for Verkada / Eagle Eye / etc.)
# ═══════════════════════════════════════════════════════════════

class CloudCameraSource(CameraSource):
    """Cloud camera API integration.

    Supported platforms:
     - verkada:   Uses Verkada Command API
     - eagle_eye: Uses Eagle Eye Networks VMS API
     - rhombus:   Uses Rhombus Systems API
     - angelcam:  Uses Angelcam Connect API

    Each platform exchanges API keys for short-lived RTSP/HLS stream URLs.
    This class handles token refresh and delegates to OpenCV for the actual
    video capture from the provided stream URL.
    """

    def __init__(self, config: SourceConfig):
        super().__init__(config)
        self._inner: Optional[OpenCVSource] = None
        self._stream_url: Optional[str] = None
        self._token_expiry: float = 0

    def _get_stream_url(self) -> Optional[str]:
        """Fetch a live stream URL from the cloud platform API.

        Override or extend per platform. Returns an RTSP / HLS URL.
        """
        platform = self.config.platform.lower()
        api_key = self.config.api_key
        camera_id = self.config.camera_id

        if not api_key:
            self._error = f"No API key configured for cloud platform '{platform}'"
            logger.error(self._error, camera_id=camera_id)
            return None

        try:
            import urllib.request
            import json

            if platform == "verkada":
                # Verkada Command API — get streaming session
                url = f"https://api.verkada.com/cameras/v1/video/stream?camera_id={camera_id}"
                req = urllib.request.Request(url, headers={
                    "x-api-key": api_key,
                    "Content-Type": "application/json",
                })
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = json.loads(resp.read())
                    return data.get("stream_url") or data.get("url")

            elif platform == "eagle_eye":
                # Eagle Eye Networks VMS — get live stream
                url = f"https://api.eagleeyenetworks.com/api/v3.0/media/liveStream?deviceId={camera_id}"
                req = urllib.request.Request(url, headers={
                    "Authorization": f"Bearer {api_key}",
                })
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = json.loads(resp.read())
                    return data.get("url") or data.get("hlsUrl")

            elif platform == "rhombus":
                # Rhombus Systems API
                url = f"https://api2.rhombussystems.com/api/camera/getSessionUrl"
                body = json.dumps({"cameraUuid": camera_id}).encode()
                req = urllib.request.Request(url, data=body, headers={
                    "x-auth-apikey": api_key,
                    "Content-Type": "application/json",
                })
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = json.loads(resp.read())
                    return data.get("federatedSessionUrl")

            elif platform == "angelcam":
                # Angelcam Connect — get MJPEG / HLS stream
                url = f"https://api.angelcam.com/v1/cameras/{camera_id}/streams/"
                req = urllib.request.Request(url, headers={
                    "Authorization": f"PersonalAccessToken {api_key}",
                })
                with urllib.request.urlopen(req, timeout=10) as resp:
                    data = json.loads(resp.read())
                    streams = data if isinstance(data, list) else data.get("results", [])
                    for s in streams:
                        if s.get("format") in ("hls", "mjpeg"):
                            return s.get("url")
                    return None

            else:
                self._error = f"Unsupported cloud platform: {platform}"
                logger.error(self._error)
                return None

        except Exception as e:
            self._error = f"Cloud API error ({platform}): {e}"
            logger.error(self._error, camera_id=camera_id)
            return None

    def open(self) -> bool:
        self._stream_url = self._get_stream_url()
        if not self._stream_url:
            return False
        # Delegate to OpenCV with the retrieved URL
        inner_cfg = SourceConfig(
            camera_id=self.config.camera_id,
            name=self.config.name,
            source_type=SourceType.URL,
            uri=self._stream_url,
            resolution=self.config.resolution,
        )
        self._inner = OpenCVSource(inner_cfg)
        return self._inner.open()

    def read(self) -> Optional[np.ndarray]:
        if self._inner:
            frame = self._inner.read()
            if frame is not None:
                self._store_frame(frame)
                self._connected = True
            else:
                self._connected = False
            return frame
        return None

    def close(self) -> None:
        if self._inner:
            self._inner.close()
        self._connected = False


# ═══════════════════════════════════════════════════════════════
# Factory
# ═══════════════════════════════════════════════════════════════

def create_source(config: SourceConfig) -> CameraSource:
    """Create the appropriate CameraSource based on config.source_type."""
    st = config.source_type
    if st in (SourceType.RTSP, SourceType.WEBCAM, SourceType.FILE,
              SourceType.URL, SourceType.HLS):
        return OpenCVSource(config)
    elif st == SourceType.MJPEG:
        return MJPEGSource(config)
    elif st == SourceType.CLOUD:
        return CloudCameraSource(config)
    else:
        raise ValueError(f"Unsupported source type: {st}")


def encode_frame_jpeg(frame: np.ndarray, quality: int = 70) -> bytes:
    """Encode a BGR frame to JPEG bytes."""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def frame_to_data_url(frame: np.ndarray, quality: int = 70) -> str:
    """Encode a BGR frame to a base64 data URL for browser display."""
    jpg = encode_frame_jpeg(frame, quality)
    b64 = base64.b64encode(jpg).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"
