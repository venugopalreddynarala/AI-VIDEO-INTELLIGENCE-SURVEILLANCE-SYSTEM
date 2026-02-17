"""
Ingestion Manager - orchestrates all video sources.

Design Decision:
    Each source runs in a dedicated reader thread that fills a shared
    asyncio queue. The manager provides an async generator interface
    so downstream pipeline stages can consume frames with `async for`.
    This decouples I/O-bound capture from compute-bound processing.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import AsyncGenerator, Dict, List, Optional

from survivalence.core.config import IngestionConfig, SourceConfig
from survivalence.core.logging import get_logger
from survivalence.core.models import FramePacket
from survivalence.ingestion.source import VideoSource, create_source

logger = get_logger(__name__)


class SourceReader(threading.Thread):
    """Thread that continuously reads from a VideoSource into an async queue."""

    def __init__(
        self,
        source: VideoSource,
        queue: asyncio.Queue,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        super().__init__(daemon=True, name=f"reader-{source.camera_id}")
        self.source = source
        self.queue = queue
        self.loop = loop
        self._stop_event = threading.Event()

    def run(self) -> None:
        fps_target = self.source.target_fps
        frame_interval = 1.0 / fps_target if fps_target > 0 else 0.033

        reconnect_attempts = 0
        max_reconnects = 10

        while not self._stop_event.is_set():
            if not self.source.is_opened:
                # Attempt reconnect for RTSP sources
                if hasattr(self.source, "reconnect"):
                    reconnect_attempts += 1
                    if reconnect_attempts > max_reconnects:
                        logger.error("Max reconnects exceeded",
                                     camera_id=self.source.camera_id)
                        break
                    if not self.source.reconnect(max_attempts=1, interval=5):
                        continue
                    reconnect_attempts = 0
                else:
                    logger.error("Source closed, stopping reader",
                                 camera_id=self.source.camera_id)
                    break

            t_start = time.perf_counter()

            packet = self.source.read()
            if packet is not None:
                # Thread-safe put into asyncio queue
                try:
                    self.loop.call_soon_threadsafe(
                        self.queue.put_nowait, packet
                    )
                except asyncio.QueueFull:
                    # Drop oldest frame to prevent backpressure
                    try:
                        self.loop.call_soon_threadsafe(self.queue.get_nowait)
                        self.loop.call_soon_threadsafe(
                            self.queue.put_nowait, packet
                        )
                    except Exception:
                        pass
            else:
                # End of file or read error
                if self.source.config.type == "file":
                    logger.info("End of file", camera_id=self.source.camera_id)
                    break

            # Throttle to target FPS
            elapsed = time.perf_counter() - t_start
            sleep_time = frame_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def stop(self) -> None:
        self._stop_event.set()


class IngestionManager:
    """Manages all video sources and provides unified frame stream."""

    def __init__(self, config: IngestionConfig) -> None:
        self.config = config
        self._sources: Dict[str, VideoSource] = {}
        self._readers: Dict[str, SourceReader] = {}
        self._queues: Dict[str, asyncio.Queue] = {}
        self._running = False

    def add_source(self, source_config: SourceConfig) -> bool:
        """Add and open a video source."""
        source = create_source(source_config)
        if not source.open():
            return False
        self._sources[source.camera_id] = source
        logger.info("Source added", camera_id=source.camera_id, name=source.name)
        return True

    def start(self, loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
        """Start reader threads for all sources."""
        if loop is None:
            loop = asyncio.get_event_loop()

        self._running = True

        for cam_id, source in self._sources.items():
            queue = asyncio.Queue(maxsize=self.config.buffer_size)
            self._queues[cam_id] = queue

            reader = SourceReader(source, queue, loop)
            self._readers[cam_id] = reader
            reader.start()
            logger.info("Reader started", camera_id=cam_id)

    async def frames(self, camera_id: str) -> AsyncGenerator[FramePacket, None]:
        """Async generator yielding frames from a specific camera."""
        queue = self._queues.get(camera_id)
        if queue is None:
            raise ValueError(f"No queue for camera: {camera_id}")

        while self._running:
            try:
                packet = await asyncio.wait_for(queue.get(), timeout=5.0)
                yield packet
            except asyncio.TimeoutError:
                continue

    async def all_frames(self) -> AsyncGenerator[FramePacket, None]:
        """Async generator yielding frames round-robin from all cameras."""
        while self._running:
            for cam_id, queue in self._queues.items():
                try:
                    packet = queue.get_nowait()
                    yield packet
                except asyncio.QueueEmpty:
                    continue
            await asyncio.sleep(0.001)  # Prevent busy-waiting

    def get_source(self, camera_id: str) -> Optional[VideoSource]:
        return self._sources.get(camera_id)

    @property
    def camera_ids(self) -> List[str]:
        return list(self._sources.keys())

    @property
    def source_count(self) -> int:
        return len(self._sources)

    def stop(self) -> None:
        """Stop all reader threads and release sources."""
        self._running = False
        for reader in self._readers.values():
            reader.stop()
        for reader in self._readers.values():
            reader.join(timeout=5)
        for source in self._sources.values():
            source.release()
        self._readers.clear()
        self._queues.clear()
        logger.info("Ingestion manager stopped")

    def status(self) -> Dict:
        """Return status of all sources."""
        return {
            cam_id: {
                "name": src.name,
                "type": src.config.type,
                "opened": src.is_opened,
                "frame_idx": src._frame_idx,
                "buffer_size": self._queues.get(cam_id, asyncio.Queue()).qsize()
                if cam_id in self._queues else 0,
            }
            for cam_id, src in self._sources.items()
        }
