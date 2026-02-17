"""
Redis cache for real-time state sharing.

Used for:
- Current track states (shared between pipeline and API)
- Real-time FPS and latency metrics
- Alert deduplication state
- WebSocket broadcast channel (pub/sub)
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import redis.asyncio as aioredis

from survivalence.core.config import RedisConfig
from survivalence.core.logging import get_logger

logger = get_logger(__name__)


class RedisCache:
    """Async Redis cache for real-time state management."""

    def __init__(self, config: RedisConfig) -> None:
        self.config = config
        self._client: Optional[aioredis.Redis] = None
        self._pubsub: Optional[aioredis.client.PubSub] = None

    async def connect(self) -> None:
        """Establish Redis connection."""
        self._client = aioredis.Redis(
            host=self.config.host,
            port=self.config.port,
            db=self.config.db,
            password=self.config.password,
            decode_responses=True,
            socket_connect_timeout=3,
            socket_timeout=3,
        )
        try:
            await self._client.ping()
            logger.info("Redis connected", host=self.config.host, port=self.config.port)
        except Exception as e:
            logger.warning("Redis connection failed, continuing without cache",
                           error=str(e))
            self._client = None

    @property
    def is_connected(self) -> bool:
        return self._client is not None

    async def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        """Set a key-value pair with optional TTL."""
        if not self._client:
            return
        ttl = ttl or self.config.ttl
        data = json.dumps(value) if not isinstance(value, str) else value
        await self._client.set(key, data, ex=ttl)

    async def get(self, key: str) -> Optional[Any]:
        """Get value by key."""
        if not self._client:
            return None
        data = await self._client.get(key)
        if data is None:
            return None
        try:
            return json.loads(data)
        except json.JSONDecodeError:
            return data

    async def delete(self, key: str) -> None:
        if not self._client:
            return
        await self._client.delete(key)

    async def set_hash(self, name: str, mapping: Dict[str, str]) -> None:
        """Set multiple fields in a hash."""
        if not self._client:
            return
        await self._client.hset(name, mapping=mapping)

    async def get_hash(self, name: str) -> Dict[str, str]:
        """Get all fields from a hash."""
        if not self._client:
            return {}
        return await self._client.hgetall(name)

    # -----------------------------------------------------------------------
    # Pub/Sub for real-time alerts
    # -----------------------------------------------------------------------

    async def publish(self, channel: str, message: Any) -> None:
        """Publish a message to a channel."""
        if not self._client:
            return
        data = json.dumps(message) if not isinstance(message, str) else message
        await self._client.publish(channel, data)

    async def subscribe(self, channel: str) -> aioredis.client.PubSub:
        """Subscribe to a channel and return PubSub object."""
        if not self._client:
            raise RuntimeError("Redis not connected")
        pubsub = self._client.pubsub()
        await pubsub.subscribe(channel)
        return pubsub

    # -----------------------------------------------------------------------
    # Pipeline-specific helpers
    # -----------------------------------------------------------------------

    async def update_camera_state(self, camera_id: str, state: Dict) -> None:
        """Update real-time camera processing state."""
        await self.set(f"camera:{camera_id}:state", state, ttl=60)

    async def get_camera_state(self, camera_id: str) -> Optional[Dict]:
        """Get current camera processing state."""
        return await self.get(f"camera:{camera_id}:state")

    async def update_tracks(self, camera_id: str, tracks: List[Dict]) -> None:
        """Update current track states for a camera."""
        await self.set(f"camera:{camera_id}:tracks", tracks, ttl=30)

    async def get_tracks(self, camera_id: str) -> Optional[List[Dict]]:
        """Get current tracks for a camera."""
        return await self.get(f"camera:{camera_id}:tracks")

    async def publish_alert(self, alert_data: Dict) -> None:
        """Publish an alert to the real-time channel."""
        await self.publish("alerts", alert_data)

    async def close(self) -> None:
        """Close Redis connection."""
        if self._client:
            await self._client.close()
            logger.info("Redis connection closed")
