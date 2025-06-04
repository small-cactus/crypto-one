# crypto_one_ft/utils/rate_limiter.py
import asyncio
import time

class RateLimiter:
    """
    Simple token bucket.  Guaranties ≤ max_per_second * 60 calls in any 60‑second window.
    """
    def __init__(self, max_per_second: float):
        self.max_per_second = max_per_second
        self.min_interval = 1.0 / max_per_second
        self.last_call = 0.0
        self._lock = asyncio.Lock()
        # store the last 60 seconds of call timestamps
        self._calls = []

    async def wait(self):
        async with self._lock:
            now = time.time()
            # prune timestamps older than 60 s
            self._calls = [t for t in self._calls if now - t < 60]
            if len(self._calls) >= self.max_per_second * 60:
                sleep_for = 60 - (now - self._calls[0]) + 0.01
                await asyncio.sleep(sleep_for)
                now = time.time()
                self._calls = [t for t in self._calls if now - t < 60]

            # throttle per‑second
            time_since_last = now - self.last_call
            if time_since_last < self.min_interval:
                await asyncio.sleep(self.min_interval - time_since_last)

            self.last_call = time.time()
            self._calls.append(self.last_call)

    # helper for debugging
    def calls_last_minute(self) -> int:
        now = time.time()
        self._calls = [t for t in self._calls if now - t < 60]
        return len(self._calls) 