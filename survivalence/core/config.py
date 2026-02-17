"""
Core configuration loader.

Design Decision:
    We use a layered YAML config with Pydantic validation. This allows:
    - Type-safe access throughout the codebase
    - Environment variable overrides for Docker/K8s deployments
    - Validation at startup to fail fast on misconfiguration
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------

class SourceConfig(BaseModel):
    id: str
    name: str
    type: str = "rtsp"
    uri: str
    fps_target: int = 15
    resolution: Tuple[int, int] = (1280, 720)
    enabled: bool = True
    zone: str = "default"


class IngestionConfig(BaseModel):
    sources: List[SourceConfig] = []
    buffer_size: int = 64
    reconnect_interval: int = 5
    max_reconnect_attempts: int = 10
    decode_threads: int = 2


class DetectionConfig(BaseModel):
    model: str = "yolov8m.pt"
    confidence_threshold: float = 0.45
    nms_threshold: float = 0.5
    target_classes: List[str] = ["person", "backpack", "suitcase", "handbag"]
    input_size: int = 640
    half_precision: bool = True
    batch_size: int = 1
    agnostic_nms: bool = False


class ByteTrackConfig(BaseModel):
    track_thresh: float = 0.5
    track_buffer: int = 30
    match_thresh: float = 0.8
    frame_rate: int = 15


class DeepSORTConfig(BaseModel):
    max_dist: float = 0.2
    min_confidence: float = 0.3
    max_iou_distance: float = 0.7
    max_age: int = 70
    n_init: int = 3
    nn_budget: int = 100


class TrajectoryConfig(BaseModel):
    max_history: int = 300
    smoothing_window: int = 5


class TrackingConfig(BaseModel):
    algorithm: str = "bytetrack"
    bytetrack: ByteTrackConfig = ByteTrackConfig()
    deepsort: DeepSORTConfig = DeepSORTConfig()
    trajectory: TrajectoryConfig = TrajectoryConfig()


class PoseConfig(BaseModel):
    enabled: bool = True
    model: str = "yolov8m-pose.pt"
    confidence_threshold: float = 0.5
    keypoint_threshold: float = 0.3


class AbandonedObjectConfig(BaseModel):
    enabled: bool = True
    stationary_threshold: int = 90
    distance_threshold: float = 150.0
    min_confidence: float = 0.6


class LoiteringConfig(BaseModel):
    enabled: bool = True
    dwell_time_threshold: int = 120
    zone_radius: float = 100.0
    min_confidence: float = 0.5


class SuddenRunningConfig(BaseModel):
    enabled: bool = True
    velocity_threshold: float = 200.0
    acceleration_threshold: float = 100.0
    min_frames: int = 5
    min_confidence: float = 0.55


class AggressionConfig(BaseModel):
    enabled: bool = True
    proximity_threshold: float = 80.0
    pose_energy_threshold: float = 0.7
    min_frames: int = 10
    min_confidence: float = 0.6


class RestrictedZoneConfig(BaseModel):
    enabled: bool = True
    zones: List[Dict[str, Any]] = []
    min_confidence: float = 0.8


class EventsConfig(BaseModel):
    abandoned_object: AbandonedObjectConfig = AbandonedObjectConfig()
    loitering: LoiteringConfig = LoiteringConfig()
    sudden_running: SuddenRunningConfig = SuddenRunningConfig()
    aggression: AggressionConfig = AggressionConfig()
    restricted_zone: RestrictedZoneConfig = RestrictedZoneConfig()


class BehaviorConfig(BaseModel):
    sequence_length: int = 30
    model_type: str = "transformer"
    model_path: str = "./models/behavior_model.pt"
    feature_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.3
    events: EventsConfig = EventsConfig()


class SeverityRange(BaseModel):
    low: Tuple[float, float] = (0.0, 0.4)
    medium: Tuple[float, float] = (0.4, 0.7)
    high: Tuple[float, float] = (0.7, 0.9)
    critical: Tuple[float, float] = (0.9, 1.0)


class EscalationConfig(BaseModel):
    medium_after: int = 10
    high_after: int = 5


class RiskEngineConfig(BaseModel):
    alert_cooldown: int = 30
    severity_levels: SeverityRange = SeverityRange()
    escalation: EscalationConfig = EscalationConfig()
    snapshot_on_alert: bool = True
    clip_duration: int = 10
    max_active_alerts: int = 500


class DatabaseConfig(BaseModel):
    type: str = "postgresql"
    host: str = "localhost"
    port: int = 5432
    name: str = "survivalence"
    user: str = "survivalence"
    password: str = "changeme"
    pool_size: int = 10
    max_overflow: int = 20

    @property
    def async_url(self) -> str:
        if self.type == "postgresql":
            return (
                f"postgresql+asyncpg://{self.user}:{self.password}"
                f"@{self.host}:{self.port}/{self.name}"
            )
        raise ValueError(f"Unsupported DB type: {self.type}")

    @property
    def sync_url(self) -> str:
        if self.type == "postgresql":
            return (
                f"postgresql://{self.user}:{self.password}"
                f"@{self.host}:{self.port}/{self.name}"
            )
        raise ValueError(f"Unsupported DB type: {self.type}")


class RedisConfig(BaseModel):
    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: Optional[str] = None
    ttl: int = 3600


class StorageConfig(BaseModel):
    database: DatabaseConfig = DatabaseConfig()
    redis: RedisConfig = RedisConfig()
    snapshots_dir: str = "./data/snapshots"
    clips_dir: str = "./data/clips"
    heatmaps_dir: str = "./data/heatmaps"
    exports_dir: str = "./data/exports"
    max_storage_gb: int = 50
    retention_days: int = 30


class APIConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: List[str] = ["*"]
    api_prefix: str = "/api"
    ws_path: str = "/ws"
    auth_enabled: bool = False
    secret_key: str = "change-this-in-production"
    rate_limit: int = 100


class DashboardConfig(BaseModel):
    enabled: bool = True
    theme: str = "dark"
    refresh_interval: int = 1000
    max_timeline_events: int = 200


class AnalyticsConfig(BaseModel):
    heatmap_resolution: Tuple[int, int] = (64, 48)
    heatmap_update_interval: int = 5
    stats_window: int = 3600
    export_format: str = "csv"


class MLOpsConfig(BaseModel):
    save_low_confidence: bool = True
    low_confidence_threshold: float = 0.5
    review_queue_size: int = 1000
    model_registry_dir: str = "./models"
    auto_export_interval: int = 86400
    versioning: bool = True


class PerformanceConfig(BaseModel):
    fps_log_interval: int = 30
    latency_window: int = 100
    profile_enabled: bool = False
    memory_limit_gb: float = 8.0


class SystemConfig(BaseModel):
    name: str = "Survivalence"
    version: str = "1.0.0"
    log_level: str = "INFO"
    log_dir: str = "./logs"
    gpu_enabled: bool = True
    device: str = "auto"
    max_workers: int = 4
    graceful_degradation: bool = True


# ---------------------------------------------------------------------------
# Root Configuration
# ---------------------------------------------------------------------------

class AppConfig(BaseModel):
    """Root configuration model with full validation."""
    system: SystemConfig = SystemConfig()
    ingestion: IngestionConfig = IngestionConfig()
    detection: DetectionConfig = DetectionConfig()
    tracking: TrackingConfig = TrackingConfig()
    pose: PoseConfig = PoseConfig()
    behavior: BehaviorConfig = BehaviorConfig()
    risk_engine: RiskEngineConfig = RiskEngineConfig()
    storage: StorageConfig = StorageConfig()
    api: APIConfig = APIConfig()
    dashboard: DashboardConfig = DashboardConfig()
    analytics: AnalyticsConfig = AnalyticsConfig()
    mlops: MLOpsConfig = MLOpsConfig()
    performance: PerformanceConfig = PerformanceConfig()


# ---------------------------------------------------------------------------
# Singleton loader
# ---------------------------------------------------------------------------

_config: Optional[AppConfig] = None


def load_config(path: Optional[str] = None) -> AppConfig:
    """Load and validate configuration from YAML file.

    Args:
        path: Path to YAML config. Defaults to config/default.yaml.
              Can be overridden by SURVIVALENCE_CONFIG env var.

    Returns:
        Validated AppConfig instance.
    """
    global _config
    if _config is not None and path is None:
        return _config

    config_path = path or os.getenv(
        "SURVIVALENCE_CONFIG",
        str(Path(__file__).parent.parent.parent / "config" / "default.yaml"),
    )

    with open(config_path, "r") as f:
        raw = yaml.safe_load(f) or {}

    _config = AppConfig(**raw)
    return _config


def get_config() -> AppConfig:
    """Return current config, loading default if needed."""
    if _config is None:
        return load_config()
    return _config


def reset_config() -> None:
    """Reset cached configuration (useful for testing)."""
    global _config
    _config = None
