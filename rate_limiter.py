import threading
import time


class TokenBucketRateLimiter:
    """线程安全的令牌桶限流器。

    - rate_per_sec: 每秒补充的令牌数（例如 10 RPM ≈ 10 / 60）
    - burst: 桶容量（允许的短时突发请求数）
    """

    def __init__(self, rate_per_sec: float, burst: float = 1.0, name: str = "default"):
        if rate_per_sec <= 0 or burst <= 0:
            raise ValueError("rate_per_sec and burst must be positive")
        self.rate_per_sec = float(rate_per_sec)
        self.burst = float(burst)
        self.name = name
        self._tokens = float(burst)
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0, timeout: float | None = None) -> float:
        """阻塞直到拿到足够令牌，返回实际等待的秒数；超时抛 TimeoutError。"""
        deadline = None if timeout is None else (time.monotonic() + timeout)
        waited = 0.0

        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = max(0.0, now - self._last)
                self._last = now
                self._tokens = min(self.burst, self._tokens + elapsed * self.rate_per_sec)

                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return waited

                deficit = tokens - self._tokens
                sleep_for = deficit / self.rate_per_sec

            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"[{self.name}] rate limiter acquire timed out")
                sleep_for = min(sleep_for, remaining)

            time.sleep(sleep_for)
            waited += sleep_for


def rpm_limiter(rpm: float, burst: float | None = None, name: str = "default") -> TokenBucketRateLimiter:
    """按每分钟请求数（RPM）构造限流器。"""
    cap = burst if burst is not None else max(1.0, rpm / 6.0)
    return TokenBucketRateLimiter(rate_per_sec=rpm / 60.0, burst=cap, name=name)