"""Production scaling primitives for SpeakSense with zero required extra dependencies.

Provides graceful dual-mode backends:
  - If REDIS_URL is configured (and `redis` is installed): distributed rate limiting,
    shared SHA-256 analysis cache, and Redis-backed async job queue across replicas.
  - Otherwise: bounded, thread-safe in-memory equivalents tuned for single-worker
    512 MB RAM containers (Render Free, local dev).
"""

from __future__ import annotations

import base64
import collections
import hmac
import json
import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

log = logging.getLogger("speaksense.scaling")

_REDIS_SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]

redis.call('ZREMRANGEBYSCORE', key, '-inf', now - window)
local count = redis.call('ZCARD', key)
if count >= limit then
    local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
    local retry_ms = window
    if oldest and oldest[2] then
        retry_ms = math.max(1000, window - (now - tonumber(oldest[2])))
    end
    return {0, math.ceil(retry_ms / 1000)}
end
redis.call('ZADD', key, now, member)
redis.call('PEXPIRE', key, window + 1000)
return {1, 0}
"""


# ── Structured JSON Logging ──────────────────────────────────
class JsonLogFormatter(logging.Formatter):
    """Single-line JSON formatter for Cloud Run, Datadog, Loki, and Kubernetes."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


# ── Optional Redis Client ────────────────────────────────────
def connect_redis(redis_url: str | None = None):
    url = (redis_url if redis_url is not None else os.environ.get("REDIS_URL", "")).strip()
    if not url:
        return None
    try:
        import redis  # optional dependency in requirements-scale.txt

        client = redis.Redis.from_url(
            url,
            decode_responses=False,
            socket_connect_timeout=2,
            socket_timeout=3,
            health_check_interval=30,
        )
        client.ping()
        log.info("Connected to Redis backend for distributed scaling.")
        return client
    except Exception as exc:
        log.warning("Redis unavailable (%s) — falling back to bounded in-memory mode.", exc)
        return None


# ── Rate Limiter (In-Memory + Distributed Redis) ─────────────
class MemoryRateLimiter:
    """Thread-safe sliding-window rate limiter with bounded key eviction."""

    def __init__(self, max_keys: int = 2000) -> None:
        self._hits: dict[str, collections.deque[float]] = collections.defaultdict(collections.deque)
        self._lock = threading.Lock()
        self._max_keys = max_keys

    def allow(self, key: str, limit: int, window_sec: float = 60.0) -> tuple[bool, int]:
        if limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - window_sec
        with self._lock:
            dq = self._hits[key]
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, int(window_sec - (now - dq[0])))
                return False, retry_after
            dq.append(now)
            if len(self._hits) > self._max_keys:
                stale = [k for k, v in self._hits.items() if not v or v[-1] < cutoff]
                for k in stale:
                    del self._hits[k]
            return True, 0


class RedisRateLimiter:
    """Atomic Redis Lua sliding-window rate limiter shared across all replicas."""

    def __init__(self, client, fallback: MemoryRateLimiter | None = None) -> None:
        self._client = client
        self._script = client.register_script(_REDIS_SLIDING_WINDOW_LUA)
        self._fallback = fallback or MemoryRateLimiter()

    def allow(self, key: str, limit: int, window_sec: float = 60.0) -> tuple[bool, int]:
        if limit <= 0:
            return True, 0
        try:
            now_ms = int(time.time() * 1000)
            window_ms = int(window_sec * 1000)
            member = f"{now_ms}:{uuid.uuid4().hex[:8]}"
            allowed, retry_after = self._script(
                keys=[f"speaksense:rl:{key}"],
                args=[now_ms, window_ms, limit, member],
            )
            return bool(int(allowed)), int(retry_after)
        except Exception as exc:
            log.warning("Redis rate-limit check failed (%s); falling back to memory.", exc)
            return self._fallback.allow(key, limit, window_sec)


def create_rate_limiter(redis_client=None):
    return RedisRateLimiter(redis_client) if redis_client is not None else MemoryRateLimiter()


# ── Bounded LRU Content-Hash Cache ───────────────────────────
class AnalysisCache:
    """SHA-256 keyed cache for /analyze results (Redis-shared or bounded LRU)."""

    def __init__(
        self,
        redis_client=None,
        ttl_sec: int = 3600,
        max_items: int = 64,
    ) -> None:
        self._redis = redis_client
        self._ttl_sec = max(0, ttl_sec)
        self._max_items = max(1, max_items)
        self._mem: collections.OrderedDict[str, tuple[float, dict]] = collections.OrderedDict()
        self._lock = threading.Lock()

    def get(self, digest: str) -> dict | None:
        if self._ttl_sec <= 0 or not digest:
            return None
        if self._redis is not None:
            try:
                raw = self._redis.get(f"speaksense:cache:{digest}")
                if raw:
                    return json.loads(raw.decode("utf-8"))
            except Exception as exc:
                log.warning("Redis cache GET failed (%s).", exc)
        now = time.monotonic()
        with self._lock:
            entry = self._mem.get(digest)
            if not entry:
                return None
            expires_at, data = entry
            if expires_at < now:
                del self._mem[digest]
                return None
            self._mem.move_to_end(digest)
            return dict(data)

    def set(self, digest: str, value: dict) -> None:
        if self._ttl_sec <= 0 or not digest:
            return
        if self._redis is not None:
            try:
                encoded = json.dumps(value, separators=(",", ":")).encode("utf-8")
                self._redis.setex(f"speaksense:cache:{digest}", self._ttl_sec, encoded)
            except Exception as exc:
                log.warning("Redis cache SET failed (%s).", exc)
        with self._lock:
            self._mem[digest] = (time.monotonic() + self._ttl_sec, dict(value))
            self._mem.move_to_end(digest)
            while len(self._mem) > self._max_items:
                self._mem.popitem(last=False)


# ── Concurrency Gate (Load Shedding) ─────────────────────────
class ConcurrencyGate:
    """Bounded semaphore preventing OOM/thrash under burst traffic."""

    def __init__(self, max_concurrent: int, wait_timeout_sec: float = 1.0) -> None:
        self._limit = max(1, int(max_concurrent))
        self._wait_timeout = max(0.0, float(wait_timeout_sec))
        self._sem = threading.BoundedSemaphore(self._limit)
        self._active = 0
        self._lock = threading.Lock()

    @property
    def active(self) -> int:
        with self._lock:
            return self._active

    @property
    def limit(self) -> int:
        return self._limit

    def acquire(self) -> bool:
        ok = self._sem.acquire(timeout=self._wait_timeout)
        if ok:
            with self._lock:
                self._active += 1
        return ok

    def release(self) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)
        self._sem.release()


# ── Async Job Queue (Redis Worker Queue or Local Thread Pool) ─
JOB_QUEUE_KEY = "speaksense:jobs:analyze"
JOB_META_PREFIX = "speaksense:job:"
JOB_AUDIO_PREFIX = "speaksense:jobaudio:"


class JobManager:
    """Async analysis job dispatcher supporting Redis workers or local fallback."""

    def __init__(
        self,
        redis_client=None,
        max_workers: int = 2,
        job_ttl_sec: int = 900,
        max_mem_jobs: int = 100,
    ) -> None:
        self._redis = redis_client
        self._ttl_sec = max(60, int(job_ttl_sec))
        self._max_mem_jobs = max(10, int(max_mem_jobs))
        self._mem: collections.OrderedDict[str, tuple[float, dict]] = collections.OrderedDict()
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max(1, max_workers), thread_name_prefix="ss-job")

    @property
    def mode(self) -> str:
        return "redis" if self._redis is not None else "local_pool"

    def save_state(self, job_id: str, payload: dict) -> None:
        if self._redis is not None:
            try:
                self._redis.setex(
                    f"{JOB_META_PREFIX}{job_id}",
                    self._ttl_sec,
                    json.dumps(payload, separators=(",", ":")).encode("utf-8"),
                )
                return
            except Exception as exc:
                log.warning("Redis job save failed (%s); using local store.", exc)
        now = time.monotonic()
        with self._lock:
            self._mem[job_id] = (now + self._ttl_sec, dict(payload))
            self._mem.move_to_end(job_id)
            while len(self._mem) > self._max_mem_jobs:
                self._mem.popitem(last=False)

    def get(self, job_id: str) -> dict | None:
        if self._redis is not None:
            try:
                raw = self._redis.get(f"{JOB_META_PREFIX}{job_id}")
                if raw:
                    return json.loads(raw.decode("utf-8"))
            except Exception as exc:
                log.warning("Redis job fetch failed (%s).", exc)
        now = time.monotonic()
        with self._lock:
            entry = self._mem.get(job_id)
            if not entry:
                return None
            exp, data = entry
            if exp < now:
                del self._mem[job_id]
                return None
            return dict(data)

    def submit(
        self,
        raw_bytes: bytes,
        filename: str,
        ext: str,
        digest: str,
        runner: Callable[[bytes, str, str, str], dict],
        on_complete: Callable[[bool], None] | None = None,
    ) -> dict:
        job_id = uuid.uuid4().hex[:16]
        now_ts = time.time()
        meta = {
            "job_id": job_id,
            "status": "queued",
            "filename": filename,
            "created_at": now_ts,
            "queue_mode": self.mode,
        }
        self.save_state(job_id, meta)

        if self._redis is not None:
            try:
                audio_key = f"{JOB_AUDIO_PREFIX}{job_id}"
                # Short TTL ensures voice audio is auto-deleted even if a worker crashes
                self._redis.setex(audio_key, min(self._ttl_sec, 300), base64.b64encode(raw_bytes))
                msg = json.dumps({
                    "job_id": job_id,
                    "filename": filename,
                    "ext": ext,
                    "digest": digest,
                    "audio_key": audio_key,
                }).encode("utf-8")
                self._redis.rpush(JOB_QUEUE_KEY, msg)
                return meta
            except Exception as exc:
                log.warning("Redis enqueue failed (%s); running job in local pool.", exc)
                meta["queue_mode"] = "local_pool"
                self.save_state(job_id, meta)

        def _exec() -> None:
            self.save_state(job_id, {**meta, "status": "processing", "started_at": time.time()})
            try:
                result = runner(raw_bytes, filename, ext, digest)
                self.save_state(job_id, {
                    "job_id": job_id,
                    "status": "completed",
                    "filename": filename,
                    "completed_at": time.time(),
                    "result": result,
                })
                if on_complete:
                    on_complete(True)
            except ValueError as exc:
                self.save_state(job_id, {
                    "job_id": job_id,
                    "status": "failed",
                    "filename": filename,
                    "error": str(exc),
                })
                if on_complete:
                    on_complete(False)
            except Exception:
                log.exception("Background job %s failed", job_id)
                self.save_state(job_id, {
                    "job_id": job_id,
                    "status": "failed",
                    "filename": filename,
                    "error": "Analysis failed for this recording.",
                })
                if on_complete:
                    on_complete(False)

        self._executor.submit(_exec)
        return meta

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=False)


# ── Lightweight Prometheus Metrics Registry ──────────────────
class MetricsRegistry:
    """Zero-dependency thread-safe counters & latency summaries (Prometheus 0.0.4)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, int] = collections.defaultdict(int)
        self._hist_sum: dict[str, float] = collections.defaultdict(float)
        self._hist_count: dict[str, int] = collections.defaultdict(int)

    def inc(self, name: str, delta: int = 1) -> None:
        with self._lock:
            self._counters[name] += delta

    def observe(self, name: str, value: float) -> None:
        with self._lock:
            self._hist_sum[name] += float(value)
            self._hist_count[name] += 1

    def render_prometheus(self, extra_gauges: dict[str, float] | None = None) -> str:
        lines: list[str] = []
        with self._lock:
            for key in sorted(self._counters):
                lines.append(f"# TYPE speaksense_{key} counter")
                lines.append(f"speaksense_{key} {self._counters[key]}")
            for key in sorted(self._hist_count):
                lines.append(f"# TYPE speaksense_{key} summary")
                lines.append(f"speaksense_{key}_sum {self._hist_sum[key]:.2f}")
                lines.append(f"speaksense_{key}_count {self._hist_count[key]}")
        if extra_gauges:
            for key, val in sorted(extra_gauges.items()):
                lines.append(f"# TYPE speaksense_{key} gauge")
                lines.append(f"speaksense_{key} {val}")
        return "\n".join(lines) + "\n"


def constant_time_token_match(provided: str | None, expected: str) -> bool:
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.strip(), expected.strip())
