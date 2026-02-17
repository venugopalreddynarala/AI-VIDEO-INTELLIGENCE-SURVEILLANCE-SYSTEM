"""
Async database manager using SQLAlchemy 2.0 + asyncpg.

Provides connection pooling, session management, and high-level
CRUD operations for all storage models.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import AsyncGenerator, Dict, List, Optional

from sqlalchemy import select, func, delete, update
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from survivalence.core.config import DatabaseConfig
from survivalence.core.logging import get_logger
from survivalence.core.models import AlertSchema, BehaviorEvent, EventType, Severity
from survivalence.storage.schemas import (
    AlertRecord,
    Base,
    CameraRecord,
    EventRecord,
    HeatmapRecord,
    ReviewItem,
)

logger = get_logger(__name__)

_db_manager: Optional["DatabaseManager"] = None


class DatabaseManager:
    """Async database connection and operation manager."""

    def __init__(self, config: DatabaseConfig) -> None:
        self.config = config
        self._engine: Optional[AsyncEngine] = None
        self._session_factory: Optional[async_sessionmaker[AsyncSession]] = None

    async def initialize(self) -> None:
        """Create engine, session factory, and ensure tables exist."""
        self._engine = create_async_engine(
            self.config.async_url,
            pool_size=self.config.pool_size,
            max_overflow=self.config.max_overflow,
            echo=False,
        )
        self._session_factory = async_sessionmaker(
            self._engine, expire_on_commit=False
        )

        # Create tables
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        logger.info("Database initialized", url=self.config.async_url)

    @asynccontextmanager
    async def session(self) -> AsyncGenerator[AsyncSession, None]:
        """Provide a transactional async session scope."""
        if self._session_factory is None:
            raise RuntimeError("Database not initialized")
        async with self._session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    # -----------------------------------------------------------------------
    # Alert operations
    # -----------------------------------------------------------------------

    async def save_alert(self, alert_schema: AlertSchema) -> None:
        """Persist an alert record."""
        async with self.session() as session:
            record = AlertRecord(
                alert_id=alert_schema.alert_id,
                event_type=alert_schema.event_type.value,
                severity=alert_schema.severity.value,
                probability=alert_schema.probability,
                camera_id=alert_schema.camera_id,
                involved_track_ids=alert_schema.involved_track_ids,
                start_time=datetime.fromisoformat(alert_schema.start_time),
                end_time=datetime.fromisoformat(alert_schema.end_time)
                if alert_schema.end_time else None,
                duration=alert_schema.duration,
                bounding_boxes=[bb.model_dump() for bb in alert_schema.bounding_boxes],
                snapshot_path=alert_schema.snapshot_url,
                clip_path=alert_schema.clip_url,
                explanation=alert_schema.explanation,
                status=alert_schema.status.value,
            )
            session.add(record)

    async def get_alerts(
        self,
        camera_id: Optional[str] = None,
        event_type: Optional[str] = None,
        severity: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict]:
        """Query alerts with filters."""
        async with self.session() as session:
            query = select(AlertRecord).order_by(AlertRecord.created_at.desc())

            if camera_id:
                query = query.where(AlertRecord.camera_id == camera_id)
            if event_type:
                query = query.where(AlertRecord.event_type == event_type)
            if severity:
                query = query.where(AlertRecord.severity == severity)
            if status:
                query = query.where(AlertRecord.status == status)

            query = query.limit(limit).offset(offset)
            result = await session.execute(query)
            records = result.scalars().all()

            return [
                {
                    "alert_id": r.alert_id,
                    "event_type": r.event_type,
                    "severity": r.severity,
                    "probability": r.probability,
                    "camera_id": r.camera_id,
                    "involved_track_ids": r.involved_track_ids,
                    "start_time": r.start_time.isoformat() if r.start_time else None,
                    "end_time": r.end_time.isoformat() if r.end_time else None,
                    "duration": r.duration,
                    "snapshot_path": r.snapshot_path,
                    "clip_path": r.clip_path,
                    "explanation": r.explanation,
                    "status": r.status,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in records
            ]

    async def update_alert_status(
        self, alert_id: str, status: str, user: str = ""
    ) -> bool:
        """Update alert status (acknowledge, resolve, false_alarm)."""
        async with self.session() as session:
            stmt = (
                update(AlertRecord)
                .where(AlertRecord.alert_id == alert_id)
                .values(status=status, reviewed_by=user,
                        updated_at=func.now())
            )
            result = await session.execute(stmt)
            return result.rowcount > 0

    # -----------------------------------------------------------------------
    # Event log operations
    # -----------------------------------------------------------------------

    async def log_event(self, event: BehaviorEvent) -> None:
        """Log a behavior event for analytics."""
        async with self.session() as session:
            record = EventRecord(
                event_type=event.event_type.value,
                camera_id=event.camera_id,
                probability=event.probability,
                track_ids=event.involved_track_ids,
                timestamp=datetime.fromtimestamp(
                    event.start_timestamp, tz=timezone.utc
                ),
                duration=event.duration,
                event_metadata={"explanation": event.explanation},
            )
            session.add(record)

    async def get_event_stats(
        self,
        camera_id: Optional[str] = None,
        hours: int = 24,
    ) -> Dict:
        """Get event statistics for analytics."""
        async with self.session() as session:
            from datetime import timedelta
            cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)

            query = select(
                EventRecord.event_type,
                func.count(EventRecord.id).label("count"),
                func.avg(EventRecord.probability).label("avg_prob"),
            ).where(EventRecord.timestamp >= cutoff)

            if camera_id:
                query = query.where(EventRecord.camera_id == camera_id)

            query = query.group_by(EventRecord.event_type)
            result = await session.execute(query)
            rows = result.all()

            return {
                row.event_type: {
                    "count": row.count,
                    "avg_probability": round(float(row.avg_prob), 3),
                }
                for row in rows
            }

    # -----------------------------------------------------------------------
    # Review queue operations
    # -----------------------------------------------------------------------

    async def add_review_item(
        self,
        event: BehaviorEvent,
        snapshot_path: Optional[str] = None,
        clip_path: Optional[str] = None,
    ) -> str:
        """Add an item to the human review queue."""
        item_id = str(uuid.uuid4())
        async with self.session() as session:
            item = ReviewItem(
                item_id=item_id,
                event_type=event.event_type.value,
                probability=event.probability,
                camera_id=event.camera_id,
                snapshot_path=snapshot_path,
                clip_path=clip_path,
                status="pending",
            )
            session.add(item)
        return item_id

    async def get_review_queue(
        self, status: str = "pending", limit: int = 50
    ) -> List[Dict]:
        """Get items from review queue."""
        async with self.session() as session:
            query = (
                select(ReviewItem)
                .where(ReviewItem.status == status)
                .order_by(ReviewItem.created_at.desc())
                .limit(limit)
            )
            result = await session.execute(query)
            items = result.scalars().all()
            return [
                {
                    "item_id": i.item_id,
                    "event_type": i.event_type,
                    "probability": i.probability,
                    "camera_id": i.camera_id,
                    "snapshot_path": i.snapshot_path,
                    "clip_path": i.clip_path,
                    "status": i.status,
                    "label": i.label,
                    "created_at": i.created_at.isoformat() if i.created_at else None,
                }
                for i in items
            ]

    async def review_item(
        self, item_id: str, label: str, reviewer: str
    ) -> bool:
        """Complete review of an item."""
        async with self.session() as session:
            stmt = (
                update(ReviewItem)
                .where(ReviewItem.item_id == item_id)
                .values(
                    label=label,
                    status="reviewed",
                    reviewer=reviewer,
                    reviewed_at=func.now(),
                )
            )
            result = await session.execute(stmt)
            return result.rowcount > 0

    # -----------------------------------------------------------------------
    # Camera operations
    # -----------------------------------------------------------------------

    async def upsert_camera(self, camera_data: Dict) -> None:
        """Insert or update camera record."""
        async with self.session() as session:
            existing = await session.execute(
                select(CameraRecord).where(
                    CameraRecord.camera_id == camera_data["camera_id"]
                )
            )
            record = existing.scalar_one_or_none()
            if record:
                for key, value in camera_data.items():
                    if hasattr(record, key):
                        setattr(record, key, value)
            else:
                record = CameraRecord(**camera_data)
                session.add(record)

    async def get_cameras(self) -> List[Dict]:
        """Get all camera records."""
        async with self.session() as session:
            result = await session.execute(
                select(CameraRecord).order_by(CameraRecord.camera_id)
            )
            cameras = result.scalars().all()
            return [
                {
                    "camera_id": c.camera_id,
                    "name": c.name,
                    "source_type": c.source_type,
                    "uri": c.uri,
                    "zone": c.zone,
                    "resolution": [c.resolution_w, c.resolution_h],
                    "fps_target": c.fps_target,
                    "enabled": c.enabled,
                    "status": c.status,
                }
                for c in cameras
            ]

    # -----------------------------------------------------------------------
    # Heatmap storage
    # -----------------------------------------------------------------------

    async def save_heatmap(
        self, camera_id: str, data: List[List[float]],
        resolution: tuple, period_start: datetime, period_end: datetime,
    ) -> None:
        """Save a heatmap snapshot."""
        async with self.session() as session:
            record = HeatmapRecord(
                camera_id=camera_id,
                resolution_w=resolution[0],
                resolution_h=resolution[1],
                data=data,
                period_start=period_start,
                period_end=period_end,
            )
            session.add(record)

    # -----------------------------------------------------------------------
    # Cleanup
    # -----------------------------------------------------------------------

    async def close(self) -> None:
        """Close database connections."""
        if self._engine:
            await self._engine.dispose()
            logger.info("Database connections closed")


def get_db_manager() -> Optional[DatabaseManager]:
    """Get the global database manager instance."""
    return _db_manager


async def init_db_manager(config: DatabaseConfig) -> DatabaseManager:
    """Initialize and return the global database manager."""
    global _db_manager
    _db_manager = DatabaseManager(config)
    await _db_manager.initialize()
    return _db_manager
