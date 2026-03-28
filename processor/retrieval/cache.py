"""
retrieval/cache.py
===================
Two-level result cache.
  L1: in-process OrderedDict (microsecond reads, bounded to 512 entries)
  L2: Redis (millisecond reads, shared across workers, TTL-based)

Redis is optional — if unavailable, L1 still works silently.
"""

from __future__ import annotations

import pickle
import sqlite3
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

from core.config import RetrievalSettings
from core.logger import log

_L1_MAX = 512
_L1_TTL = 60   # seconds — short so stale results don't linger after new ingestion


class ResultCache:

    def __init__(self, settings: RetrievalSettings):
        self.settings = settings
        self._redis = None
        self._sqlite = None
        self._l1: OrderedDict[str, tuple[Any, float]] = OrderedDict()

    async def connect(self):
        self._connect_sqlite()
        if not self.settings.cache_enabled:
            log.info("Result cache disabled.")
            return
        try:
            import redis.asyncio as aioredis
            self._redis = aioredis.from_url(
                self.settings.redis_url,
                socket_connect_timeout=2,
                socket_timeout=1,
                decode_responses=False,
            )
            await self._redis.ping()
            log.info("Redis cache connected: %s", self.settings.redis_url)
        except Exception as exc:
            log.warning("Redis unavailable (%s) — using L1 + SQLite cache.", exc)
            self._redis = None

    async def close(self):
        if self._redis:
            await self._redis.aclose()
        if self._sqlite:
            self._sqlite.close()
            self._sqlite = None

    async def get(self, key: str) -> Any | None:
        # L1
        if (entry := self._l1.get(key)) is not None:
            value, expires_at = entry
            if time.monotonic() < expires_at:
                self._l1.move_to_end(key)
                return value
            del self._l1[key]

        # L2
        if self._redis:
            try:
                raw = await self._redis.get(key)
                if raw:
                    value = pickle.loads(raw)
                    self._l1_set(key, value, _L1_TTL)
                    return value
            except Exception as exc:
                log.debug("Redis get error: %s", exc)
        if self._sqlite:
            try:
                row = self._sqlite.execute(
                    "SELECT payload, expires_at FROM cache_entries WHERE cache_key=?",
                    (key,),
                ).fetchone()
                if row:
                    payload, expires_at = row
                    if expires_at is None or expires_at > time.time():
                        value = pickle.loads(payload)
                        self._l1_set(key, value, _L1_TTL)
                        return value
                    self._sqlite.execute("DELETE FROM cache_entries WHERE cache_key=?", (key,))
                    self._sqlite.commit()
            except Exception as exc:
                log.debug("SQLite cache get error: %s", exc)
        return None

    async def set(self, key: str, value: Any, ttl: int | None = None):
        ttl = ttl or self.settings.cache_ttl_seconds
        self._l1_set(key, value, min(ttl, _L1_TTL))
        if self._redis:
            try:
                raw = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
                await self._redis.setex(key, ttl, raw)
            except Exception as exc:
                log.debug("Redis set error: %s", exc)
        if self._sqlite:
            try:
                raw = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
                expires_at = time.time() + ttl
                self._sqlite.execute(
                    """
                    INSERT INTO cache_entries(cache_key, payload, expires_at)
                    VALUES(?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        payload=excluded.payload,
                        expires_at=excluded.expires_at
                    """,
                    (key, raw, expires_at),
                )
                self._sqlite.commit()
            except Exception as exc:
                log.debug("SQLite cache set error: %s", exc)

    def _l1_set(self, key: str, value: Any, ttl: int):
        if len(self._l1) >= _L1_MAX:
            self._l1.popitem(last=False)
        self._l1[key] = (value, time.monotonic() + ttl)

    def _connect_sqlite(self) -> None:
        if self._sqlite is not None:
            return
        db_path = Path(self.settings.cache_db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._sqlite = sqlite3.connect(str(db_path))
        self._sqlite.execute(
            """
            CREATE TABLE IF NOT EXISTS cache_entries (
                cache_key TEXT PRIMARY KEY,
                payload BLOB NOT NULL,
                expires_at REAL
            )
            """
        )
        self._sqlite.execute(
            "DELETE FROM cache_entries WHERE expires_at IS NOT NULL AND expires_at < ?",
            (time.time(),),
        )
        self._sqlite.commit()

    def get_snapshot(self) -> dict[str, Any]:
        sqlite_entries = 0
        if self._sqlite is not None:
            try:
                row = self._sqlite.execute("SELECT COUNT(*) FROM cache_entries").fetchone()
                sqlite_entries = int(row[0]) if row else 0
            except Exception:
                sqlite_entries = 0
        return {
            "enabled": self.settings.cache_enabled,
            "redis_connected": self._redis is not None,
            "sqlite_enabled": self._sqlite is not None,
            "l1_entries": len(self._l1),
            "sqlite_entries": sqlite_entries,
        }
