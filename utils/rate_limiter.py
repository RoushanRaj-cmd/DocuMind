"""Sliding-window rate limiter with optional Redis backend and in-memory fallback."""

import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional

from utils.logger import setup_logger

logger = setup_logger(__name__)


class RateLimiter:
    """Enforces per-session request quotas across concurrent chat sessions."""

    def __init__(
        self,
        max_requests: int = 20,
        window_seconds: int = 60,
        redis_url: Optional[str] = None,
    ) -> None:
        if max_requests < 1 or window_seconds < 1:
            raise ValueError("max_requests and window_seconds must be >= 1")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._memory_windows: Dict[str, Deque[float]] = defaultdict(deque)
        self._redis = None

        if redis_url:
            try:
                import redis

                client = redis.Redis.from_url(redis_url, socket_connect_timeout=1)
                client.ping()
                self._redis = client
                logger.info("Connected rate limiter to Redis.")
            except Exception as exc:
                logger.warning("Redis unavailable (%s); falling back to in-memory limiter.", exc)

    def allow(self, key: str, now: Optional[float] = None) -> bool:
        """Return True if the request is within quota, False if rate-limited."""
        ts = time.time() if now is None else now

        if self._redis is not None:
            redis_key = f"documind:rl:{key}"
            window_start = ts - self.window_seconds
            pipe = self._redis.pipeline()
            pipe.zremrangebyscore(redis_key, 0, window_start)
            pipe.zcard(redis_key)
            _, count = pipe.execute()
            if count >= self.max_requests:
                return False
            pipe = self._redis.pipeline()
            pipe.zadd(redis_key, {f"{ts}": ts})
            pipe.expire(redis_key, self.window_seconds)
            pipe.execute()
            return True

        bucket = self._memory_windows[key]
        cutoff = ts - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False
        bucket.append(ts)
        return True
