"""Dedicated horizontal DSP worker consuming Redis analysis jobs.

Run one or more replicas alongside the API:
    REDIS_URL=redis://redis:6379/0 python -m src.worker
    docker compose up --scale worker=4
"""

from __future__ import annotations

import base64
import json
import logging
import os
import signal
import sys
import tempfile
import time
from pathlib import Path

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
):
    os.environ.setdefault(_env_k, "1")
os.environ.setdefault("JOBLIB_MULTIPROCESSING", "0")

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from api import _run_analysis, prewarm_models
from scaling import JOB_QUEUE_KEY, AnalysisCache, JobManager, JsonLogFormatter, connect_redis

log = logging.getLogger("speaksense.worker")
_STOP = False


def _handle_stop(signum, _frame) -> None:
    global _STOP
    log.info("Received signal %s — shutting down worker cleanly after current job.", signum)
    _STOP = True


def _configure_logging() -> None:
    handler = logging.StreamHandler()
    if os.environ.get("SPEAKSENSE_JSON_LOGS", "false").lower() == "true":
        handler.setFormatter(JsonLogFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s  %(name)s  %(message)s"))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, os.environ.get("SPEAKSENSE_LOG_LEVEL", "INFO").upper(), logging.INFO))


def run_worker() -> None:
    _configure_logging()
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    redis_client = connect_redis()
    if redis_client is None:
        log.error("REDIS_URL must point to a reachable Redis server to run src.worker.")
        sys.exit(1)

    ttl_sec = int(os.environ.get("SPEAKSENSE_CACHE_TTL_SEC", "3600"))
    job_ttl_sec = int(os.environ.get("SPEAKSENSE_JOB_TTL_SEC", "900"))
    cache = AnalysisCache(redis_client=redis_client, ttl_sec=ttl_sec)
    jobs = JobManager(redis_client=redis_client, job_ttl_sec=job_ttl_sec)

    warmed = prewarm_models()
    log.info("Worker ready | prewarmed_models=%s | queue=%s", warmed, JOB_QUEUE_KEY)

    while not _STOP:
        item = redis_client.blpop(JOB_QUEUE_KEY, timeout=2)
        if not item:
            continue

        _, raw_msg = item
        job = json.loads(raw_msg.decode("utf-8"))
        job_id = job["job_id"]
        filename = job.get("filename", "recording.wav")
        ext = job.get("ext", ".wav")
        digest = job.get("digest", "")
        audio_key = job.get("audio_key", "")
        tmp_path = None

        jobs.save_state(job_id, {
            "job_id": job_id,
            "status": "processing",
            "filename": filename,
            "started_at": time.time(),
        })
        try:
            cached = cache.get(digest) if digest else None
            if cached is not None:
                cached["filename"] = filename
                result = cached
            else:
                encoded = redis_client.get(audio_key)
                if not encoded:
                    raise ValueError("Audio payload expired before worker picked up the job.")
                fd, tmp_path = tempfile.mkstemp(prefix="speaksense_wk_", suffix=ext)
                with os.fdopen(fd, "wb") as out:
                    out.write(base64.b64decode(encoded))
                result = _run_analysis(tmp_path, filename)
                if digest:
                    cache.set(digest, result)

            jobs.save_state(job_id, {
                "job_id": job_id,
                "status": "completed",
                "filename": filename,
                "completed_at": time.time(),
                "result": result,
            })
            log.info("Completed job %s (%s)", job_id, filename)
        except ValueError as exc:
            jobs.save_state(job_id, {
                "job_id": job_id,
                "status": "failed",
                "filename": filename,
                "error": str(exc),
            })
        except Exception:
            log.exception("Failed job %s", job_id)
            jobs.save_state(job_id, {
                "job_id": job_id,
                "status": "failed",
                "filename": filename,
                "error": "Analysis failed for this recording.",
            })
        finally:
            if audio_key:
                try:
                    redis_client.delete(audio_key)
                except Exception:
                    pass
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    log.info("Worker stopped cleanly.")


if __name__ == "__main__":
    run_worker()
