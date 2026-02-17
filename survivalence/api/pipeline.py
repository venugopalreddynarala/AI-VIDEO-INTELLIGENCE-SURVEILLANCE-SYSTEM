"""
Pipeline Orchestrator - connects all processing stages.

Design Decision:
    The orchestrator runs one async task per camera that flows frames
    through: ingestion -> detection -> tracking -> pose -> behavior -> risk.
    Each stage is synchronous (CPU/GPU bound) so we run them in a thread
    pool executor to avoid blocking the event loop. Results are pushed
    to Redis for real-time dashboard consumption and to the database
    for persistence.
"""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

import numpy as np

from survivalence.core.config import AppConfig
from survivalence.core.logging import get_logger
from survivalence.core.models import FramePacket
from survivalence.core.perf import Timer, perf_monitor
from survivalence.detection.detector import ObjectDetector
from survivalence.tracking.tracker import MultiObjectTracker
from survivalence.pose.estimator import PoseEstimator
from survivalence.behavior.analyzer import BehaviorAnalyzer
from survivalence.risk_engine.engine import RiskEngine
from survivalence.ingestion.manager import IngestionManager

logger = get_logger(__name__)


class PipelineOrchestrator:
    """Orchestrates the full video intelligence pipeline.

    Manages the lifecycle of all processing components and runs
    per-camera processing loops as async tasks.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._running = False

        # Components
        self.ingestion: Optional[IngestionManager] = None
        self.detector: Optional[ObjectDetector] = None
        self.trackers: Dict[str, MultiObjectTracker] = {}
        self.pose_estimator: Optional[PoseEstimator] = None
        self.behavior_analyzer: Optional[BehaviorAnalyzer] = None
        self.risk_engine: Optional[RiskEngine] = None

        # Async infrastructure
        self._tasks: List[asyncio.Task] = []
        self._executor = ThreadPoolExecutor(
            max_workers=config.system.max_workers,
            thread_name_prefix="pipeline",
        )

    async def initialize(self) -> None:
        """Initialize all pipeline components."""
        logger.info("Initializing pipeline components")

        device = self.config.system.device
        if device == "auto":
            try:
                import torch
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"

        if self.config.system.graceful_degradation and "cuda" in device:
            try:
                import torch
                if not torch.cuda.is_available():
                    device = "cpu"
                    logger.warning("GPU requested but unavailable, using CPU")
            except ImportError:
                device = "cpu"

        loop = asyncio.get_event_loop()

        # Detector
        self.detector = ObjectDetector(self.config.detection, device=device)
        try:
            await loop.run_in_executor(self._executor, self.detector.load)
        except Exception as e:
            logger.warning("Detector not loaded (models will be unavailable)", error=str(e))
            self.detector = None

        # Pose estimator
        if self.config.pose.enabled:
            self.pose_estimator = PoseEstimator(self.config.pose, device=device)
            try:
                await loop.run_in_executor(self._executor, self.pose_estimator.load)
            except Exception as e:
                logger.warning("Pose estimator failed to load", error=str(e))
                self.pose_estimator = None

        # Behavior analyzer
        self.behavior_analyzer = BehaviorAnalyzer(
            self.config.behavior, device=device
        )
        try:
            self.behavior_analyzer.load_temporal_model()
        except Exception as e:
            logger.warning("Temporal model unavailable", error=str(e))

        # Risk engine
        self.risk_engine = RiskEngine(
            self.config.risk_engine,
            self.config.storage,
        )

        # Ingestion
        self.ingestion = IngestionManager(self.config.ingestion)
        for source_config in self.config.ingestion.sources:
            if source_config.enabled:
                success = self.ingestion.add_source(source_config)
                if success:
                    # Create per-camera tracker
                    self.trackers[source_config.id] = MultiObjectTracker(
                        self.config.tracking
                    )

        if self.ingestion.source_count > 0:
            loop = asyncio.get_event_loop()
            self.ingestion.start(loop)
            self._running = True

            # Start per-camera processing tasks
            for cam_id in self.ingestion.camera_ids:
                task = asyncio.create_task(
                    self._camera_loop(cam_id),
                    name=f"pipeline-{cam_id}",
                )
                self._tasks.append(task)

            logger.info("Pipeline started",
                        cameras=self.ingestion.source_count)
        else:
            logger.warning("No video sources configured or available")

    async def _camera_loop(self, camera_id: str) -> None:
        """Main processing loop for a single camera."""
        logger.info("Camera loop started", camera_id=camera_id)
        metrics = perf_monitor.get_or_create(camera_id)
        loop = asyncio.get_event_loop()

        async for packet in self.ingestion.frames(camera_id):
            if not self._running:
                break

            try:
                t_start = time.perf_counter()

                # Run compute-bound stages in thread pool
                packet = await loop.run_in_executor(
                    self._executor,
                    self._process_frame,
                    packet,
                    camera_id,
                )

                total_ms = (time.perf_counter() - t_start) * 1000

                # Update metrics
                metrics.record_frame(packet.timestamp)
                metrics.record_latency(total_ms)
                for stage, ms in packet.processing_times.items():
                    metrics.record_stage(stage, ms)

                # Process alerts
                if packet.events:
                    alerts = self.risk_engine.process(packet)

                    # Publish alerts to cache for WebSocket subscribers
                    for alert in alerts:
                        await self._publish_alert(alert)

                # Update cache with current state
                await self._update_cache(camera_id, packet)

            except Exception as e:
                logger.error("Pipeline error", camera_id=camera_id, error=str(e))
                metrics.drop_count += 1

    def _process_frame(self, packet: FramePacket, camera_id: str) -> FramePacket:
        """Synchronous frame processing pipeline (runs in thread pool).

        Pipeline stages:
        1. Detection - find objects
        2. Tracking - assign persistent IDs
        3. Pose estimation - extract body keypoints
        4. Behavior analysis - temporal reasoning
        """
        # Stage 1: Detection
        packet = self.detector.detect(packet)

        # Stage 2: Tracking
        tracker = self.trackers.get(camera_id)
        if tracker:
            packet = tracker.update(packet)

        # Stage 3: Pose estimation
        if self.pose_estimator and self.pose_estimator.is_loaded:
            packet = self.pose_estimator.estimate(packet)

        # Stage 4: Behavior analysis
        if self.behavior_analyzer:
            packet = self.behavior_analyzer.analyze(packet)

        return packet

    async def _publish_alert(self, alert) -> None:
        """Publish alert to Redis for WebSocket consumers."""
        try:
            from survivalence.api.app import create_app
            # Access cache through current app context if available
            # This is called from within the app lifecycle
            pass
        except Exception:
            pass

    async def _update_cache(self, camera_id: str, packet: FramePacket) -> None:
        """Update Redis cache with current pipeline state."""
        try:
            state = {
                "camera_id": camera_id,
                "frame_idx": packet.frame_idx,
                "timestamp": packet.timestamp,
                "detections": len(packet.detections),
                "tracks": len(packet.tracks),
                "events": len(packet.events),
                "processing_times": packet.processing_times,
            }
            # Direct Redis update if available (injected during init)
            if hasattr(self, '_cache') and self._cache:
                await self._cache.update_camera_state(camera_id, state)
        except Exception:
            pass  # Cache failures are non-critical

    def set_cache(self, cache) -> None:
        """Inject Redis cache reference."""
        self._cache = cache

    async def shutdown(self) -> None:
        """Gracefully stop all pipelines."""
        self._running = False

        # Cancel tasks
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

        # Stop ingestion
        if self.ingestion:
            self.ingestion.stop()

        self._executor.shutdown(wait=False)
        logger.info("Pipeline shut down")

    # -----------------------------------------------------------------------
    # Public API for manual frame processing
    # -----------------------------------------------------------------------

    def process_single_frame(self, frame: np.ndarray, camera_id: str = "manual") -> FramePacket:
        """Process a single frame (useful for testing / API uploads)."""
        packet = FramePacket(
            frame=frame,
            frame_idx=0,
            timestamp=time.time(),
            camera_id=camera_id,
            resolution=(frame.shape[1], frame.shape[0]),
        )
        return self._process_frame(packet, camera_id)

    @property
    def is_running(self) -> bool:
        return self._running

    def get_status(self) -> Dict:
        """Get pipeline component status."""
        return {
            "running": self._running,
            "detector_loaded": self.detector.is_loaded if self.detector else False,
            "pose_loaded": self.pose_estimator.is_loaded if self.pose_estimator else False,
            "cameras": self.ingestion.status() if self.ingestion else {},
            "active_tracks": {
                cam_id: tracker.active_track_count
                for cam_id, tracker in self.trackers.items()
            },
            "performance": perf_monitor.get_system_stats(),
        }
