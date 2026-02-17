"""
Performance monitoring utilities.

Tracks FPS, latency, memory usage, and provides graceful degradation logic.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Optional

import psutil

from survivalence.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class PipelineMetrics:
    """Real-time performance metrics for one camera pipeline."""
    camera_id: str
    fps_window: deque = field(default_factory=lambda: deque(maxlen=100))
    latency_window: deque = field(default_factory=lambda: deque(maxlen=100))
    stage_times: Dict[str, deque] = field(default_factory=dict)
    frame_count: int = 0
    drop_count: int = 0
    start_time: float = field(default_factory=time.time)

    def record_frame(self, timestamp: float) -> None:
        self.fps_window.append(timestamp)
        self.frame_count += 1

    def record_latency(self, latency_ms: float) -> None:
        self.latency_window.append(latency_ms)

    def record_stage(self, stage: str, duration_ms: float) -> None:
        if stage not in self.stage_times:
            self.stage_times[stage] = deque(maxlen=100)
        self.stage_times[stage].append(duration_ms)

    @property
    def fps(self) -> float:
        if len(self.fps_window) < 2:
            return 0.0
        elapsed = self.fps_window[-1] - self.fps_window[0]
        if elapsed <= 0:
            return 0.0
        return (len(self.fps_window) - 1) / elapsed

    @property
    def avg_latency_ms(self) -> float:
        if not self.latency_window:
            return 0.0
        return sum(self.latency_window) / len(self.latency_window)

    @property
    def uptime(self) -> float:
        return time.time() - self.start_time

    def stage_avg(self, stage: str) -> float:
        times = self.stage_times.get(stage)
        if not times:
            return 0.0
        return sum(times) / len(times)

    def to_dict(self) -> Dict:
        return {
            "camera_id": self.camera_id,
            "fps": round(self.fps, 1),
            "avg_latency_ms": round(self.avg_latency_ms, 1),
            "frame_count": self.frame_count,
            "drop_count": self.drop_count,
            "uptime_seconds": round(self.uptime, 1),
            "stages": {
                k: round(self.stage_avg(k), 2) for k in self.stage_times
            },
        }


class PerformanceMonitor:
    """Global performance monitor across all camera pipelines."""

    def __init__(self) -> None:
        self._pipelines: Dict[str, PipelineMetrics] = {}

    def get_or_create(self, camera_id: str) -> PipelineMetrics:
        if camera_id not in self._pipelines:
            self._pipelines[camera_id] = PipelineMetrics(camera_id=camera_id)
        return self._pipelines[camera_id]

    def get_system_stats(self) -> Dict:
        """Get system-level resource stats."""
        mem = psutil.virtual_memory()
        cpu_pct = psutil.cpu_percent(interval=0.1)

        gpu_info = self._get_gpu_info()

        return {
            "cpu_percent": cpu_pct,
            "memory_used_gb": round(mem.used / (1024 ** 3), 2),
            "memory_total_gb": round(mem.total / (1024 ** 3), 2),
            "memory_percent": mem.percent,
            "gpu": gpu_info,
            "pipelines": {
                cid: m.to_dict() for cid, m in self._pipelines.items()
            },
        }

    @staticmethod
    def _get_gpu_info() -> Optional[Dict]:
        try:
            import torch
            if torch.cuda.is_available():
                return {
                    "name": torch.cuda.get_device_name(0),
                    "memory_used_mb": round(
                        torch.cuda.memory_allocated(0) / (1024 ** 2), 1
                    ),
                    "memory_total_mb": round(
                        torch.cuda.get_device_properties(0).total_mem / (1024 ** 2), 1
                    ),
                }
        except Exception:
            pass
        return None

    def should_degrade(self, memory_limit_gb: float = 8.0) -> bool:
        """Check if we should reduce quality to stay within limits."""
        mem = psutil.virtual_memory()
        used_gb = mem.used / (1024 ** 3)
        return used_gb > memory_limit_gb


# Global singleton
perf_monitor = PerformanceMonitor()


class Timer:
    """Context manager for timing code blocks."""

    def __init__(self, name: str = ""):
        self.name = name
        self.elapsed_ms: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000
