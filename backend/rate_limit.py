from __future__ import annotations

import threading
import time
from collections import OrderedDict, deque


class SlidingWindowRateLimiter:
    """Rate limiter en mémoire par IP (fenêtre glissante) avec borne mémoire LRU anti-fuite."""

    def __init__(
        self,
        max_requests: int = 30,
        window_seconds: int = 3600,
        max_keys: int = 10_000,
    ) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self.max_keys = max(16, int(max_keys))
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()
        self._ops = 0

    def _prune_expired_locked(self, cutoff: float) -> None:
        stale_keys: list[str] = []
        for k, bucket in self._hits.items():
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if not bucket:
                stale_keys.append(k)
        for k in stale_keys:
            self._hits.pop(k, None)

    def allow(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        clean_key = (key or "unknown").strip()[:128] or "unknown"
        with self._lock:
            self._ops += 1
            if self._ops % 64 == 0 or len(self._hits) >= self.max_keys:
                self._prune_expired_locked(cutoff)

            bucket = self._hits.get(clean_key)
            if bucket is None:
                while len(self._hits) >= self.max_keys:
                    self._hits.popitem(last=False)
                bucket = deque()
                self._hits[clean_key] = bucket
            else:
                self._hits.move_to_end(clean_key)
                while bucket and bucket[0] < cutoff:
                    bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])))
                return False, retry_after
            bucket.append(now)
            return True, 0

    def tracked_keys_count(self) -> int:
        with self._lock:
            return len(self._hits)
