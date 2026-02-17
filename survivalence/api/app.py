"""
FastAPI application factory and lifecycle management.

Design Decision:
    We use FastAPI's lifespan context manager to initialize and tear down
    shared resources (database, Redis, pipeline) exactly once. The app
    stores references to singletons via app.state, which routers access
    through dependency injection. This avoids global mutable state.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from survivalence.core.config import AppConfig, load_config
from survivalence.core.logging import get_logger, setup_logging

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    """Application startup and shutdown lifecycle."""
    config: AppConfig = app.state.config

    setup_logging(config.system.log_level, config.system.log_dir)
    logger.info("Starting Survivalence", version=config.system.version)

    # Initialize Redis cache (optional - degrade gracefully)
    from survivalence.storage.cache import RedisCache
    cache = RedisCache(config.storage.redis)
    try:
        await cache.connect()
    except Exception as e:
        logger.warning("Redis connect error", error=str(e))
    app.state.cache = cache

    # Initialize database (optional - degrade gracefully if unavailable)
    db = None
    try:
        from survivalence.storage.database import init_db_manager
        db = await init_db_manager(config.storage.database)
        app.state.db = db
    except Exception as e:
        logger.warning("Database unavailable, running without persistence", error=str(e))
        app.state.db = None

    # Initialize pipeline components
    from survivalence.api.pipeline import PipelineOrchestrator
    pipeline = PipelineOrchestrator(config)
    await pipeline.initialize()
    app.state.pipeline = pipeline

    # Start real-time simulation engine (demo mode – animated camera streams + alert generation)
    sim = None
    try:
        from survivalence.api.simulation import SimulationEngine
        sim = SimulationEngine()
        await sim.start()
        app.state.simulation = sim
        logger.info("Simulation engine started (demo mode)")
    except Exception as e:
        logger.warning("Simulation engine failed to start", error=str(e))

    # Start frame streamer for real camera sources
    streamer = None
    try:
        from survivalence.ingestion.frame_streamer import FrameStreamer
        from survivalence.ingestion.sources import SourceConfig, SourceType
        streamer = FrameStreamer()
        # Load camera sources from config (only enabled ones)
        for src_cfg in config.ingestion.sources:
            if not src_cfg.enabled:
                continue
            try:
                sc = SourceConfig(
                    camera_id=src_cfg.id,
                    name=src_cfg.name,
                    source_type=SourceType(src_cfg.type),
                    uri=src_cfg.uri,
                    fps_target=src_cfg.fps_target,
                    resolution=src_cfg.resolution,
                )
                streamer.add_source(sc)
            except Exception as e:
                logger.warning("Failed to configure source",
                             camera_id=src_cfg.id, error=str(e))
        await streamer.start()
        app.state.frame_streamer = streamer
        logger.info("Frame streamer started (with YOLOv8s real-time detection + pose)",
                   sources=len(streamer.sources))
    except Exception as e:
        logger.warning("Frame streamer failed to start", error=str(e))
        app.state.frame_streamer = None

    # Initialize alert engine (real-time AI-based alert generation)
    alert_engine = None
    try:
        from survivalence.detection.alert_engine import AlertEngine, set_alert_engine
        alert_engine = AlertEngine(
            cooldown_seconds=30.0,
            crowd_threshold=5,
            loiter_threshold_seconds=120,
            running_velocity_threshold=200.0,
        )
        set_alert_engine(alert_engine)
        app.state.alert_engine = alert_engine
        logger.info("Alert engine initialized (restricted zones, loitering, crowds, running)")
    except Exception as e:
        logger.warning("Alert engine failed to start", error=str(e))

    # Initialize video recorder (rolling buffer + alert-triggered recording)
    recorder = None
    try:
        from survivalence.detection.recorder import VideoRecorder, set_recorder
        clips_dir = config.storage.clips_dir if hasattr(config.storage, 'clips_dir') else "./data/clips"
        recorder = VideoRecorder(
            clips_dir=clips_dir,
            buffer_seconds=15.0,
            default_fps=10.0,
            retention_days=config.storage.retention_days if hasattr(config.storage, 'retention_days') else 30,
        )
        set_recorder(recorder)
        app.state.recorder = recorder
        logger.info("Video recorder initialized", clips_dir=clips_dir)
    except Exception as e:
        logger.warning("Video recorder failed to start", error=str(e))

    logger.info("Survivalence started successfully")

    yield  # Application runs

    # Shutdown
    logger.info("Shutting down Survivalence")
    if streamer:
        await streamer.stop()
    if sim:
        await sim.stop()
    await pipeline.shutdown()
    if db:
        await db.close()
    await cache.close()


def create_app(config: AppConfig | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    if config is None:
        config = load_config()

    app = FastAPI(
        title="Survivalence API",
        description="AI Video Intelligence System - Behavior Prediction from Surveillance Streams",
        version=config.system.version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.state.config = config

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount static files for dashboard
    import os
    static_dir = os.path.join(os.path.dirname(__file__), "..", "dashboard", "static")
    if os.path.exists(static_dir):
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

    # Mount clips directory for video playback
    clips_dir = config.storage.clips_dir if hasattr(config.storage, 'clips_dir') else "./data/clips"
    os.makedirs(clips_dir, exist_ok=True)
    app.mount("/clips", StaticFiles(directory=clips_dir), name="clips")

    # Register routers
    from survivalence.api.routers.alerts import router as alerts_router
    from survivalence.api.routers.cameras import router as cameras_router
    from survivalence.api.routers.analytics import router as analytics_router
    from survivalence.api.routers.system import router as system_router
    from survivalence.api.routers.websocket import router as ws_router
    from survivalence.api.routers.dashboard import router as dashboard_router
    from survivalence.api.routers.review import router as review_router

    prefix = config.api.api_prefix
    app.include_router(alerts_router, prefix=prefix)
    app.include_router(cameras_router, prefix=prefix)
    app.include_router(analytics_router, prefix=prefix)
    app.include_router(system_router, prefix=prefix)
    app.include_router(review_router, prefix=prefix)
    from survivalence.api.routers.video import router as video_router
    from survivalence.api.routers.recordings import router as recordings_router
    app.include_router(ws_router)
    app.include_router(video_router)
    app.include_router(recordings_router)
    app.include_router(dashboard_router)

    @app.get("/health")
    async def health():
        return {"status": "ok", "version": config.system.version}

    return app


# Module-level app for uvicorn (e.g. uvicorn survivalence.api.app:app)
app = create_app()
