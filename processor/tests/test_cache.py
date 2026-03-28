"""
test_cache.py
==============
Unit tests for the two-level caching system (L1 OrderedDict + L2 Redis).
"""

import asyncio
from core.config import RetrievalSettings
from retrieval.cache import ResultCache


def test_cache_l1_get_set():
    """Test in-process L1 cache set/get with TTL."""
    async def _run():
        settings = RetrievalSettings(cache_enabled=False)  # Disable Redis
        cache = ResultCache(settings)
        await cache.connect()
        await cache.set("test_key", {"data": "value"}, ttl=60)
        result = await cache.get("test_key")
        assert result is not None
        assert result["data"] == "value"
        await cache.close()
    asyncio.run(_run())


def test_cache_l1_ttl_expiry():
    """Test L1 cache TTL expiration."""
    async def _run():
        settings = RetrievalSettings(cache_enabled=False)
        cache = ResultCache(settings)
        await cache.connect()
        await cache.set("expiring_key", {"data": "value"}, ttl=1)
        result = await cache.get("expiring_key")
        assert result is not None
        await asyncio.sleep(1.1)
        result = await cache.get("expiring_key")
        assert result is None
        await cache.close()
    asyncio.run(_run())


def test_cache_disabled():
    """Test behavior when cache is disabled."""
    async def _run():
        settings = RetrievalSettings(cache_enabled=False)
        cache = ResultCache(settings)
        await cache.connect()
        await cache.set("test_key", {"data": "value"})
        result = await cache.get("test_key")
        assert result is not None
        await cache.close()
    asyncio.run(_run())


def test_cache_sqlite_persists_when_redis_is_unavailable(tmp_path):
    async def _run():
        settings = RetrievalSettings(
            cache_enabled=True,
            redis_url="redis://127.0.0.1:6399/0",
            cache_db_path=str(tmp_path / "retrieval_cache.sqlite"),
        )
        cache_a = ResultCache(settings)
        await cache_a.connect()
        await cache_a.set("persisted_key", {"data": "value"}, ttl=60)
        await cache_a.close()

        cache_b = ResultCache(settings)
        await cache_b.connect()
        result = await cache_b.get("persisted_key")
        await cache_b.close()

        assert result is not None
        assert result["data"] == "value"
    asyncio.run(_run())
