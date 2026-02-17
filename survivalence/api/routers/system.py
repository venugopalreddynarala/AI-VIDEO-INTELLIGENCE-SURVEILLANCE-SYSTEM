"""
System API router.

Endpoints for system status, configuration, and pipeline control.
"""

from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter(prefix="/system", tags=["system"])


@router.get("/status")
async def system_status(request: Request):
    """Get comprehensive system status."""
    pipeline = request.app.state.pipeline
    return pipeline.get_status()


@router.get("/config")
async def get_config(request: Request):
    """Get current system configuration (sanitized)."""
    config = request.app.state.config
    # Return config without sensitive fields
    return {
        "system": config.system.model_dump(),
        "detection": config.detection.model_dump(),
        "tracking": {
            "algorithm": config.tracking.algorithm,
            "bytetrack": config.tracking.bytetrack.model_dump(),
        },
        "pose": {"enabled": config.pose.enabled, "model": config.pose.model},
        "behavior": {
            "model_type": config.behavior.model_type,
            "sequence_length": config.behavior.sequence_length,
            "events": config.behavior.events.model_dump(),
        },
        "risk_engine": config.risk_engine.model_dump(),
    }


@router.get("/performance")
async def performance_metrics(request: Request):
    """Get detailed performance metrics."""
    from survivalence.core.perf import perf_monitor
    return perf_monitor.get_system_stats()


@router.post("/pipeline/start")
async def start_pipeline(request: Request):
    """Start or restart the processing pipeline."""
    pipeline = request.app.state.pipeline
    if pipeline.is_running:
        return {"status": "already_running"}
    await pipeline.initialize()
    return {"status": "started"}


@router.post("/pipeline/stop")
async def stop_pipeline(request: Request):
    """Stop the processing pipeline."""
    pipeline = request.app.state.pipeline
    if not pipeline.is_running:
        return {"status": "already_stopped"}
    await pipeline.shutdown()
    return {"status": "stopped"}
