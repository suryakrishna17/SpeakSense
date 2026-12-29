"""SpeakSense v3 FastAPI backend.

Industry-grade, language-agnostic clinical speech screening API:
  - 86 acoustic parameters + recording quality gate + composite voice index
  - Universal multilingual transcription & English translation (99+ Whisper languages)
  - Per-IP sliding-window rate limiting, security headers, X-Request-ID correlation
  - Lean footprint tuned for Render Free (512 MB RAM) and Docker deployments
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import ipaddress
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

# Pin numerical/ML thread pools to 1 so fractional-vCPU containers (Render Free 0.1 vCPU)
# never stall or OOM spawning host-node core counts.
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
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from classification import classify_speaker, load_model_bundle, load_model_metrics, run_extended_models
from explainability import (
    compute_disfluency_screening,
    compute_fatigue_risk,
    compute_voice_quality_index,
    explain_all,
)
from feature_extraction import (
    ALL_FEATURE_NAMES,
    FEATURE_CATALOGUE,
    TOTAL_FEATURES,
    extract_all_features,
)
from preprocess import normalize_to_temp_wav
from scaling import (
    AnalysisCache,
    ConcurrencyGate,
    JobManager,
    JsonLogFormatter,
    MemoryRateLimiter,
    MetricsRegistry,
    connect_redis,
    constant_time_token_match,
    create_rate_limiter,
)
from store import ScreeningStore, authenticate_tenant, parse_api_keys
from transcription import (
    SUPPORTED_LANGUAGES,
    is_valid_language_code,
    transcribe_via_groq,
    translate_via_groq,
)

# ── Configuration ────────────────────────────────────────────
API_VERSION = "3.2.0"
MAX_UPLOAD_MB = int(os.environ.get("SPEAKSENSE_MAX_UPLOAD_MB", "25"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_JOB_UPLOAD_MB = int(os.environ.get("SPEAKSENSE_MAX_JOB_MB", "10"))
MAX_JOB_UPLOAD_BYTES = MAX_JOB_UPLOAD_MB * 1024 * 1024
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.environ.get("SPEAKSENSE_GROQ_MODEL", "whisper-large-v3-turbo").strip()
WHISPER_MODEL = os.environ.get("SPEAKSENSE_WHISPER_MODEL", "medium").strip()
HF_TOKEN = os.environ.get("HUGGINGFACE_TOKEN", "").strip()
ENABLE_TRAINING = os.environ.get("SPEAKSENSE_ENABLE_TRAINING", "false").lower() == "true"
RATE_LIMIT_POST_PER_MIN = int(os.environ.get("SPEAKSENSE_RATE_LIMIT_PER_MIN", "30"))
RATE_LIMIT_TRANSCRIBE_PER_MIN = int(os.environ.get("SPEAKSENSE_RATE_LIMIT_TRANSCRIBE_PER_MIN", "10"))
RATE_LIMIT_GROQ_GLOBAL_PER_MIN = int(os.environ.get("SPEAKSENSE_RATE_LIMIT_GROQ_GLOBAL_PER_MIN", "60"))
RATE_LIMIT_GET_PER_MIN = int(os.environ.get("SPEAKSENSE_RATE_LIMIT_GET_PER_MIN", "180"))
MAX_CONCURRENT_ANALYZE = int(os.environ.get("SPEAKSENSE_MAX_CONCURRENT_ANALYZE", "2"))
MAX_CONCURRENT_GROQ = int(os.environ.get("SPEAKSENSE_MAX_CONCURRENT_GROQ", "4"))
CONCURRENCY_WAIT_SEC = float(os.environ.get("SPEAKSENSE_CONCURRENCY_WAIT_SEC", "1.0"))
CACHE_TTL_SEC = int(os.environ.get("SPEAKSENSE_CACHE_TTL_SEC", "3600"))
CACHE_MAX_ITEMS = int(os.environ.get("SPEAKSENSE_CACHE_MAX_ITEMS", "64"))
JOB_TTL_SEC = int(os.environ.get("SPEAKSENSE_JOB_TTL_SEC", "900"))
METRICS_TOKEN = os.environ.get("SPEAKSENSE_METRICS_TOKEN", "").strip()
JSON_LOGS = os.environ.get("SPEAKSENSE_JSON_LOGS", "false").lower() == "true"
API_KEYS = parse_api_keys()
CORS_ORIGINS = [
    o.strip() for o in os.environ.get("SPEAKSENSE_CORS_ORIGINS", "*").split(",") if o.strip()
]
LOG_LEVEL = os.environ.get("SPEAKSENSE_LOG_LEVEL", "INFO").upper()

ALLOWED_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".aac", ".mp4", ".opus"}
DEMO_SAMPLE_PATH = ROOT_DIR / "sample.wav"
MODEL_TASKS = (
    "age_classification",
    "gender_classification",
    "typicality_classification",
    "emotion_classification",
    "parkinsons_research",
)
_REQ_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_JOB_ID_RE = re.compile(r"^[a-f0-9]{16}$")
_GROQ_PATHS = {"/transcribe", "/transcribe/diarized", "/translate"}
_NO_STORE_PATHS = {"/analyze", "/transcribe", "/transcribe/diarized", "/translate", "/report", "/v2/jobs/analyze"}

_log_handler = logging.StreamHandler()
_log_handler.setFormatter(
    JsonLogFormatter()
    if JSON_LOGS
    else logging.Formatter("%(asctime)s  %(levelname)-7s  %(name)s  %(message)s")
)
logging.root.handlers.clear()
logging.root.addHandler(_log_handler)
logging.root.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
log = logging.getLogger("speaksense")


# ── Scaling Singletons (Redis-optional, Render Free safe) ────
_RateLimiter = MemoryRateLimiter  # backwards-compatible alias
_redis = connect_redis()
_limiter = create_rate_limiter(_redis)
_cache = AnalysisCache(redis_client=_redis, ttl_sec=CACHE_TTL_SEC, max_items=CACHE_MAX_ITEMS)
_analyze_gate = ConcurrencyGate(MAX_CONCURRENT_ANALYZE, wait_timeout_sec=CONCURRENCY_WAIT_SEC)
_groq_gate = ConcurrencyGate(MAX_CONCURRENT_GROQ, wait_timeout_sec=CONCURRENCY_WAIT_SEC)
_jobs = JobManager(redis_client=_redis, max_workers=MAX_CONCURRENT_ANALYZE, job_ttl_sec=JOB_TTL_SEC)
_metrics = MetricsRegistry()
_store = ScreeningStore()
_warmed_models: list[str] = []


def prewarm_models() -> list[str]:
    """Load trained sklearn ensembles once per worker so first requests have zero cold lag."""
    loaded: list[str] = []
    for task in MODEL_TASKS:
        if load_model_bundle(task) is not None:
            loaded.append(task)
    return loaded


def _sanitize_request_id(raw: str | None) -> str:
    candidate = (raw or "").strip()
    return candidate if _REQ_ID_RE.match(candidate) else uuid.uuid4().hex[:12]


def _sanitize_display_filename(name: str | None) -> str:
    leaf = (name or "upload.wav").replace("\\", "/").split("/")[-1]
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", "", leaf).strip()
    return cleaned[:120] or "upload.wav"


def _parse_ip(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return str(ipaddress.ip_address(value.strip()))
    except ValueError:
        return None


def _client_ip(request: Request) -> str:
    # Prefer proxy-overwritten edge headers (Cloudflare/Render) and validate IP syntax
    # so spoofed non-IP strings cannot bloat the rate-limiter table.
    for hdr in ("cf-connecting-ip", "true-client-ip"):
        ip = _parse_ip(request.headers.get(hdr))
        if ip:
            return ip
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        ip = _parse_ip(fwd.split(",")[0])
        if ip:
            return ip
    if request.client and request.client.host:
        return request.client.host[:64]
    return "unknown"


# ── Capability detection ─────────────────────────────────────
def _installed(*modules: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in modules)


HAS_REPORT = _installed("reportlab")
HAS_LOCAL_WHISPER = _installed("faster_whisper")
HAS_DIARIZATION = _installed("torch", "pyannote.audio")


def transcription_engine() -> str | None:
    if GROQ_API_KEY:
        return "groq"
    if HAS_LOCAL_WHISPER:
        return "local"
    return None


def capabilities() -> dict:
    engine = transcription_engine()
    models_dir = ROOT_DIR / "models"
    loaded_tasks = [
        t for t in MODEL_TASKS
        if (models_dir / f"{t}_model.pkl").exists()
    ]
    return {
        "analyze": True,
        "report": HAS_REPORT,
        "transcribe": engine is not None,
        "translate": bool(GROQ_API_KEY),
        "transcription_engine": engine,
        "transcription_languages": SUPPORTED_LANGUAGES,
        "accepts_any_iso2": True,
        "diarize": HAS_DIARIZATION and bool(HF_TOKEN),
        "training": ENABLE_TRAINING,
        "demo_sample": DEMO_SAMPLE_PATH.exists(),
        "models_loaded": len(loaded_tasks) > 0,
        "loaded_models": loaded_tasks,
        "async_jobs": True,
        "queue_mode": _jobs.mode,
        "distributed_state": _redis is not None,
        "persistence_store": _store.enabled,
    }


# ── Lazy local heavy models ──────────────────────────────────
_whisper_model = None
_diar_pipeline = None


def _get_whisper():
    global _whisper_model
    if _whisper_model is None:
        from transcription import load_whisper_model
        log.info("Loading local faster-whisper '%s'...", WHISPER_MODEL)
        _whisper_model = load_whisper_model(WHISPER_MODEL)
    return _whisper_model


def _get_diarizer():
    global _diar_pipeline
    if _diar_pipeline is None:
        from diarization import get_diarization_pipeline
        log.info("Loading pyannote diarization pipeline...")
        _diar_pipeline = get_diarization_pipeline(HF_TOKEN)
    return _diar_pipeline


# ── Helpers ──────────────────────────────────────────────────
def _cleanup(*paths: str | None) -> None:
    for path in paths:
        if path and os.path.exists(path):
            try:
                os.unlink(path)
            except OSError as exc:
                log.warning("Could not remove temp file %s: %s", path, exc)


def save_upload_stream(
    file: UploadFile,
    content_length: str | None = None,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> tuple[str, str, str]:
    safe_name = _sanitize_display_filename(file.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXT:
        label = ext or "(none)"
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{label}'. Allowed: {', '.join(sorted(ALLOWED_EXT))}",
        )

    limit_mb = max(1, round(max_bytes / (1024 * 1024)))
    if content_length:
        try:
            if int(content_length) > max_bytes + (2 * 1024 * 1024):
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds {limit_mb} MB upload limit.",
                )
        except ValueError:
            pass

    fd, tmp_path = tempfile.mkstemp(prefix="speaksense_in_", suffix=ext)
    hasher = hashlib.sha256()
    total = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {limit_mb} MB upload limit.",
                    )
                hasher.update(chunk)
                out.write(chunk)
    except Exception:
        _cleanup(tmp_path)
        raise

    if total == 0:
        _cleanup(tmp_path)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    log.info("Accepted upload '%s' (%.1f KB)", safe_name, total / 1024)
    return tmp_path, safe_name, hasher.hexdigest()


def _extract_key_features(features: dict) -> dict:
    return {
        "f0_mean_hz": round(float(features.get("f0_mean_hz", 0)), 2),
        "f0_median_hz": round(float(features.get("f0_median_hz", 0)), 2),
        "f0_iqr_hz": round(float(features.get("f0_iqr_hz", 0)), 2),
        "f0_std_hz": round(float(features.get("f0_std_hz", 0)), 2),
        "jitter_local_pct": round(float(features.get("jitter_local_pct", 0)), 4),
        "shimmer_local_db": round(float(features.get("shimmer_local_db", 0)), 4),
        "hnr_mean_db": round(float(features.get("hnr_mean_db", 0)), 2),
        "voiced_fraction": round(float(features.get("voiced_fraction", 0)), 4),
        "pause_count": int(features.get("pause_count", 0)),
        "avg_pause_duration_sec": round(float(features.get("avg_pause_duration_sec", 0)), 3),
        "syllable_rate_hz": round(float(features.get("syllable_rate_hz", 0)), 2),
        "articulation_rate_hz": round(float(features.get("articulation_rate_hz", 0)), 2),
        "speech_rate_approx": round(float(features.get("speech_rate_approx", 0)), 4),
        "f1_mean_hz": round(float(features.get("f1_mean_hz", 0)), 2),
        "f2_mean_hz": round(float(features.get("f2_mean_hz", 0)), 2),
        "spectral_centroid_mean": round(float(features.get("spectral_centroid_mean", 0)), 2),
        "estimated_snr_db": round(float(features.get("estimated_snr_db", 0)), 2),
        "total_duration_sec": round(float(features.get("total_duration_sec", 0)), 2),
    }


def _run_analysis(raw_path: str, filename: str) -> dict:
    t0 = time.perf_counter()
    wav_path = None
    try:
        wav_path, y, sr = normalize_to_temp_wav(raw_path)
        t_norm = time.perf_counter()
        extracted = extract_all_features(wav_path, y=y, sr=sr, include_contours=True)
        t_feat = time.perf_counter()
        features = extracted["features"]
        recording_quality = extracted["recording_quality"]
        classification = classify_speaker(features)
        t_cls = time.perf_counter()
        explanation = explain_all(features, classification, recording_quality=recording_quality)
        voice_index = compute_voice_quality_index(features)
        fatigue_risk = compute_fatigue_risk(features, recording_quality=recording_quality)
        disfluency = compute_disfluency_screening(features)
        extended_ml = run_extended_models(features)
        norm_ms = (t_norm - t0) * 1000
        feat_ms = (t_feat - t_norm) * 1000
        cls_ms = (t_cls - t_feat) * 1000
        explain_ms = (time.perf_counter() - t_cls) * 1000
        _metrics.observe("analysis_norm_ms", norm_ms)
        _metrics.observe("analysis_feat_ms", feat_ms)
        _metrics.observe("analysis_cls_ms", cls_ms)
        _metrics.inc("analyses_completed_total")
        log.info(
            "Analysis stages for '%s': norm=%.0fms feat=%.0fms cls=%.0fms explain=%.0fms",
            filename,
            norm_ms,
            feat_ms,
            cls_ms,
            explain_ms,
        )

        all_features = {k: features.get(k, 0.0) for k in ALL_FEATURE_NAMES}
        mfccs = [round(float(features.get(f"mfcc_{i}_mean", 0)), 4) for i in range(1, 14)]
        mode = classification.get("mode", "clinical_heuristic")

        return {
            "filename": filename,
            "version": API_VERSION,
            "classification": {
                "age": classification["age"],
                "gender": classification["gender"],
                "typicality": classification["typicality"],
                "mode": mode,
                "summary": classification["summary"],
            },
            "recording_quality": recording_quality,
            "voice_quality_index": voice_index,
            "extended_screening": {
                "emotion": extended_ml["emotion"],
                "fatigue_risk": fatigue_risk,
                "disfluency": disfluency,
                "parkinsons_research": extended_ml["parkinsons_research"],
            },
            "explanation": explanation,
            "key_features": _extract_key_features(features),
            "all_features": all_features,
            "mfccs": mfccs,
            "contours": extracted["contours"],
            "model_mode": mode,
            "model_note": (
                "Predictions generated by trained pure scikit-learn ensembles (RandomForest + HistGradientBoosting + RBF-SVM) evaluated via speaker-disjoint StratifiedGroupKFold."
                if mode == "ensemble_ml"
                else "No trained model weights are loaded — using transparent clinical acoustic thresholds."
            ),
            "total_features_extracted": TOTAL_FEATURES,
            "processing_ms": round((time.perf_counter() - t0) * 1000),
        }
    finally:
        _cleanup(wav_path)


# ── Models ───────────────────────────────────────────────────
class ReportPayload(BaseModel):
    filename: str = Field(default="analysis.wav", max_length=128)
    classification: dict
    key_features: dict = Field(default_factory=dict)
    all_features: dict = Field(default_factory=dict)
    transcript_segments: list[dict] = Field(default_factory=list, max_length=100)
    explanation: dict | None = None

    @field_validator("classification")
    @classmethod
    def _cap_classification(cls, v: dict) -> dict:
        if len(v) > 12 or len(json.dumps(v)) > 16_384:
            raise ValueError("classification payload exceeds size limit.")
        return v

    @field_validator("key_features")
    @classmethod
    def _cap_key_features(cls, v: dict) -> dict:
        if len(v) > 40:
            raise ValueError("key_features exceeds maximum entry count.")
        return v

    @field_validator("all_features")
    @classmethod
    def _cap_all_features(cls, v: dict) -> dict:
        if len(v) > 150:
            raise ValueError("all_features exceeds maximum entry count.")
        return v

    @field_validator("transcript_segments")
    @classmethod
    def _cap_segments(cls, v: list[dict]) -> list[dict]:
        if len(json.dumps(v)) > 65_536:
            raise ValueError("transcript_segments payload exceeds size limit.")
        return v

    @field_validator("explanation")
    @classmethod
    def _cap_explanation(cls, v: dict | None) -> dict | None:
        if v is not None and len(json.dumps(v)) > 65_536:
            raise ValueError("explanation payload exceeds size limit.")
        return v


# ── App & Middleware ─────────────────────────────────────────
@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _warmed_models
    if "*" in CORS_ORIGINS:
        log.warning(
            "SECURITY WARNING: SPEAKSENSE_CORS_ORIGINS is wildcard ('*'). "
            "Set it to your exact frontend origin in production (e.g. https://speak-sense-eight.vercel.app)."
        )
    _warmed_models = prewarm_models()
    log.info(
        "SpeakSense API v%s ready | features=%d | warmed=%s | queue=%s | redis=%s | store=%s",
        API_VERSION,
        TOTAL_FEATURES,
        _warmed_models,
        _jobs.mode,
        _redis is not None,
        _store.enabled,
    )
    yield
    _jobs.shutdown()


app = FastAPI(
    title="SpeakSense API",
    description="Language-agnostic Clinical Speech Diagnostic & Acoustic Telemetry Engine",
    version=API_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "X-Request-ID", "X-API-Key"],
    expose_headers=["X-Request-ID", "X-Process-Time-ms", "X-Cache", "Retry-After"],
)


@app.middleware("http")
async def security_timing_and_ratelimit(request: Request, call_next):
    req_id = _sanitize_request_id(request.headers.get("x-request-id"))
    path = request.url.path

    # Skip rate limiting for OPTIONS preflight & probes
    if request.method != "OPTIONS" and path not in ("/health", "/ready", "/metrics", "/"):
        ip = _client_ip(request)
        if request.method == "POST" and path in _GROQ_PATHS:
            bucket, limit = f"{ip}:groq", RATE_LIMIT_TRANSCRIBE_PER_MIN
            g_ok, g_retry = _limiter.allow("global:groq", RATE_LIMIT_GROQ_GLOBAL_PER_MIN)
            if not g_ok:
                _metrics.inc("rate_limited_total")
                return JSONResponse(
                    status_code=429,
                    content={"error": f"Server transcription quota busy. Retry in {g_retry}s."},
                    headers={"Retry-After": str(g_retry), "X-Request-ID": req_id},
                )
        elif request.method == "POST":
            bucket, limit = f"{ip}:post", RATE_LIMIT_POST_PER_MIN
        else:
            bucket, limit = f"{ip}:get", RATE_LIMIT_GET_PER_MIN
        allowed, retry_after = _limiter.allow(bucket, limit)
        if not allowed:
            _metrics.inc("rate_limited_total")
            return JSONResponse(
                status_code=429,
                content={"error": f"Rate limit exceeded. Please wait {retry_after}s and try again."},
                headers={"Retry-After": str(retry_after), "X-Request-ID": req_id},
            )

    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000

    _metrics.inc("requests_total")
    if response.status_code >= 500:
        _metrics.inc("errors_5xx_total")
    if path not in ("/health", "/ready", "/metrics", "/"):
        _metrics.observe("request_duration_ms", elapsed_ms)

    response.headers["X-Request-ID"] = req_id
    response.headers["X-Process-Time-ms"] = f"{elapsed_ms:.0f}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "microphone=(self)"
    if path in _NO_STORE_PATHS or path.startswith("/v2/"):
        response.headers["Cache-Control"] = "no-store"

    if path not in ("/health", "/ready", "/metrics", "/"):
        log.info("[%s] %s %s -> %s (%.0f ms)", req_id, request.method, path, response.status_code, elapsed_ms)
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, _exc: Exception):
    log.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error. Please try again with a valid audio recording."},
    )


# ── Routes ───────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "name": "SpeakSense",
        "version": API_VERSION,
        "description": "Language-agnostic Clinical Speech Diagnostic & Acoustic Telemetry Engine",
        "capabilities": capabilities(),
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": API_VERSION,
        "total_features": TOTAL_FEATURES,
        "capabilities": capabilities(),
        "limits": {
            "max_upload_mb": MAX_UPLOAD_MB,
            "max_concurrent_analyze": MAX_CONCURRENT_ANALYZE,
            "rate_limit_post_per_min": RATE_LIMIT_POST_PER_MIN,
            "rate_limit_transcribe_per_min": RATE_LIMIT_TRANSCRIBE_PER_MIN,
        },
    }


@app.get("/ready")
def ready():
    """Readiness probe verifying trained models and optional Redis connectivity."""
    expected = [
        t for t in MODEL_TASKS if (ROOT_DIR / "models" / f"{t}_model.pkl").exists()
    ]
    redis_status = "disabled"
    if _redis is not None:
        try:
            _redis.ping()
            redis_status = "ok"
        except Exception:
            redis_status = "degraded"
    models_ok = len(expected) == 0 or len(_warmed_models) >= len(expected) or len(prewarm_models()) >= len(expected)
    status_code = 200 if models_ok else 503
    return JSONResponse(
        status_code=status_code,
        content={
            "ready": models_ok,
            "models_expected": len(expected),
            "models_warmed": len(_warmed_models),
            "redis": redis_status,
            "store": "enabled" if _store.enabled else "disabled",
            "queue_mode": _jobs.mode,
            "active_analyses": _analyze_gate.active,
            "max_concurrent_analyze": _analyze_gate.limit,
        },
    )


@app.get("/metrics")
def metrics(request: Request):
    """Prometheus 0.0.4 metrics endpoint (optionally gated by SPEAKSENSE_METRICS_TOKEN)."""
    if METRICS_TOKEN:
        auth = request.headers.get("authorization", "")
        bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        token = bearer or request.headers.get("x-metrics-token", "")
        if not constant_time_token_match(token, METRICS_TOKEN):
            raise HTTPException(status_code=401, detail="Unauthorized metrics request.")
    body = _metrics.render_prometheus({
        "active_analyses": float(_analyze_gate.active),
        "max_concurrent_analyze": float(_analyze_gate.limit),
        "active_groq_calls": float(_groq_gate.active),
    })
    return PlainTextResponse(body, media_type="text/plain; version=0.0.4; charset=utf-8")


@app.get("/languages")
def languages():
    return {
        "default": "auto",
        "accepts_any_iso2": True,
        "languages": SUPPORTED_LANGUAGES,
    }


@app.get("/features/catalogue")
def feature_catalogue():
    return {
        "total_features": TOTAL_FEATURES,
        "categories": FEATURE_CATALOGUE,
    }


@app.get("/models/metrics")
def model_metrics():
    """Return speaker-disjoint CV benchmark metrics and dataset provenance."""
    data = load_model_metrics()
    if not data:
        return {"available": False, "message": "No trained model metrics found."}
    # Strip host-specific absolute model_path before exposing publicly
    sanitized_models = {}
    for task, info in (data.get("models") or {}).items():
        if isinstance(info, dict):
            clean = {k: v for k, v in info.items() if k != "model_path"}
            sanitized_models[task] = clean
    return {"available": True, **{**data, "models": sanitized_models}}


@app.get("/demo/sample")
def demo_sample():
    if not DEMO_SAMPLE_PATH.exists():
        raise HTTPException(status_code=404, detail="Demo sample audio not found on server.")
    return FileResponse(DEMO_SAMPLE_PATH, media_type="audio/wav", filename="speaksense_demo.wav")


@app.post("/analyze")
def analyze_audio(request: Request, file: UploadFile = File(...)):
    """Normalize upload, extract 86 language-agnostic features, contours, quality gate & verdict."""
    raw_path, safe_name, digest = save_upload_stream(file, request.headers.get("content-length"))
    try:
        cached = _cache.get(digest)
        if cached is not None:
            _metrics.inc("cache_hits_total")
            cached["filename"] = safe_name
            return JSONResponse(cached, headers={"X-Cache": "HIT"})
        _metrics.inc("cache_misses_total")

        if not _analyze_gate.acquire():
            _metrics.inc("shed_503_total")
            return JSONResponse(
                status_code=503,
                content={"error": "Analysis workers are temporarily busy. Please retry in a few seconds."},
                headers={"Retry-After": "3"},
            )
        try:
            result = _run_analysis(raw_path, safe_name)
        finally:
            _analyze_gate.release()

        _cache.set(digest, result)
        return JSONResponse(result, headers={"X-Cache": "MISS"})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        _cleanup(raw_path)


def _run_job_bytes(raw_bytes: bytes, filename: str, ext: str, digest: str) -> dict:
    cached = _cache.get(digest) if digest else None
    if cached is not None:
        _metrics.inc("cache_hits_total")
        cached["filename"] = filename
        return cached
    fd, tmp_path = tempfile.mkstemp(prefix="speaksense_job_", suffix=ext)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(raw_bytes)
        result = _run_analysis(tmp_path, filename)
        if digest:
            _cache.set(digest, result)
        return result
    finally:
        _cleanup(tmp_path)


@app.post("/v2/jobs/analyze", status_code=202)
def enqueue_analyze_job(request: Request, file: UploadFile = File(...)):
    """Submit an asynchronous analysis job (202 Accepted) backed by Redis workers or local pool."""
    raw_path, safe_name, digest = save_upload_stream(
        file, request.headers.get("content-length"), max_bytes=MAX_JOB_UPLOAD_BYTES
    )
    ext = Path(safe_name).suffix.lower()
    try:
        cached = _cache.get(digest)
        if cached is not None:
            _metrics.inc("cache_hits_total")
            cached["filename"] = safe_name
            return JSONResponse(cached, status_code=200, headers={"X-Cache": "HIT"})
        raw_bytes = Path(raw_path).read_bytes()
    finally:
        _cleanup(raw_path)

    _metrics.inc("jobs_enqueued_total")
    meta = _jobs.submit(
        raw_bytes=raw_bytes,
        filename=safe_name,
        ext=ext,
        digest=digest,
        runner=_run_job_bytes,
        on_complete=lambda ok: _metrics.inc("jobs_completed_total" if ok else "jobs_failed_total"),
    )
    return JSONResponse(
        status_code=202,
        content={**meta, "status_url": f"/v2/jobs/{meta['job_id']}"},
        headers={"Retry-After": "2"},
    )


@app.get("/v2/jobs/{job_id}")
def get_job_status(job_id: str):
    """Poll status/result of an asynchronous analysis job."""
    if not _JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID format.")
    meta = _jobs.get(job_id)
    if meta is None:
        raise HTTPException(status_code=404, detail="Job not found or expired.")
    return JSONResponse(meta)


def _require_tenant(request: Request) -> str:
    if not _store.enabled:
        raise HTTPException(
            status_code=503,
            detail="Persistence store is not configured (set DATABASE_URL and install requirements-scale.txt).",
        )
    if not API_KEYS:
        raise HTTPException(
            status_code=503,
            detail="Multi-tenant API keys are not configured (set SPEAKSENSE_API_KEYS).",
        )
    auth = request.headers.get("authorization", "")
    bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    key = bearer or request.headers.get("x-api-key", "")
    tenant_id = authenticate_tenant(key, API_KEYS)
    if not tenant_id:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")
    return tenant_id


@app.get("/v2/screenings")
def list_screenings(request: Request, limit: int = 50):
    """List tenant-scoped anonymized screening summaries (requires Postgres + API key)."""
    tenant_id = _require_tenant(request)
    return {"items": _store.list_summaries(tenant_id, limit=limit)}


@app.post("/v2/screenings", status_code=201)
def create_screening(request: Request, payload: ReportPayload):
    """Persist an anonymized screening summary (no raw audio ever stored)."""
    tenant_id = _require_tenant(request)
    screening_id = _store.save_summary(
        tenant_id,
        {
            "filename": _sanitize_display_filename(payload.filename),
            "version": API_VERSION,
            "model_mode": payload.classification.get("mode", "clinical_heuristic"),
            "classification": payload.classification,
            "key_features": payload.key_features,
        },
    )
    return {"id": screening_id}


@app.delete("/v2/screenings/{screening_id}")
def delete_screening(request: Request, screening_id: str):
    """Delete a tenant-scoped screening summary."""
    tenant_id = _require_tenant(request)
    if not _JOB_ID_RE.match(screening_id):
        raise HTTPException(status_code=400, detail="Invalid screening ID format.")
    if not _store.delete_summary(tenant_id, screening_id):
        raise HTTPException(status_code=404, detail="Screening not found.")
    return {"deleted": True}


@app.post("/transcribe")
def transcribe_audio(request: Request, file: UploadFile = File(...), language: str = "auto"):
    """Transcribe speech in any of 99+ languages (auto-detect default) via Groq Whisper or local fallback."""
    engine = transcription_engine()
    if engine is None:
        return JSONResponse(
            {"error": "Transcription is not configured on this server (set GROQ_API_KEY or install faster-whisper)."},
            status_code=503,
        )
    lang = (language or "auto").strip().lower()
    if not is_valid_language_code(lang):
        lang = "auto"

    if not _groq_gate.acquire():
        _metrics.inc("shed_503_total")
        return JSONResponse(
            status_code=503,
            content={"error": "Transcription service is temporarily busy. Retry shortly."},
            headers={"Retry-After": "3"},
        )

    raw_path, safe_name, _digest = save_upload_stream(file, request.headers.get("content-length"))
    wav_path = None
    try:
        wav_path, _, _ = normalize_to_temp_wav(raw_path, max_duration_sec=180)
        if engine == "groq":
            out = transcribe_via_groq(wav_path, GROQ_API_KEY, language=lang, model=GROQ_MODEL)
            return JSONResponse({"filename": safe_name, "diarized": False, "num_speakers": 1, **out})

        from transcription import transcribe_segment
        model = _get_whisper()
        chunks = transcribe_segment(wav_path, model, language=lang)
        full_text = " ".join(c["text"] for c in chunks)
        duration = round(max((c["end"] for c in chunks), default=0.0), 2)
        word_count = len(full_text.split()) if full_text else 0
        segments = [
            {
                "speaker": "speaker-1",
                "start": c["start"],
                "end": c["end"],
                "duration": c["duration"],
                "transcription": c["text"],
            }
            for c in chunks
        ]
        return JSONResponse({
            "filename": safe_name,
            "engine": "local",
            "task": "transcribe",
            "model": WHISPER_MODEL,
            "language": lang,
            "is_rtl": False,
            "duration_sec": duration,
            "word_count": word_count,
            "speaking_pace_wpm": round((word_count / duration) * 60.0, 1) if duration > 0.5 else 0.0,
            "transcription": full_text,
            "segments": segments,
            "diarized": False,
            "num_speakers": 1,
        })
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)
    finally:
        _groq_gate.release()
        _cleanup(raw_path, wav_path)


@app.post("/translate")
def translate_audio(request: Request, file: UploadFile = File(...)):
    """Translate speech from ANY spoken language directly into English via Groq Whisper."""
    if not GROQ_API_KEY:
        return JSONResponse(
            {"error": "Translation requires GROQ_API_KEY to be configured on this server."},
            status_code=503,
        )

    if not _groq_gate.acquire():
        _metrics.inc("shed_503_total")
        return JSONResponse(
            status_code=503,
            content={"error": "Translation service is temporarily busy. Retry shortly."},
            headers={"Retry-After": "3"},
        )

    raw_path, safe_name, _digest = save_upload_stream(file, request.headers.get("content-length"))
    wav_path = None
    try:
        wav_path, _, _ = normalize_to_temp_wav(raw_path, max_duration_sec=180)
        out = translate_via_groq(wav_path, GROQ_API_KEY, model=GROQ_MODEL)
        return JSONResponse({"filename": safe_name, "diarized": False, "num_speakers": 1, **out})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)
    finally:
        _groq_gate.release()
        _cleanup(raw_path, wav_path)


@app.post("/transcribe/diarized")
def transcribe_diarized_audio(request: Request, file: UploadFile = File(...), language: str = "auto"):
    """Speaker-diarized transcription when pyannote + HF_TOKEN are installed, else single-speaker."""
    if not (HAS_DIARIZATION and HF_TOKEN and HAS_LOCAL_WHISPER):
        return transcribe_audio(request=request, file=file, language=language)

    raw_path, safe_name, _digest = save_upload_stream(file, request.headers.get("content-length"))
    wav_path = None
    seg_paths: list[str] = []
    try:
        from diarization import diarize_audio
        from transcription import transcribe_all_speakers

        wav_path, _, _ = normalize_to_temp_wav(raw_path)
        diar_segments = diarize_audio(wav_path, _get_diarizer())
        seg_paths = [s.get("segment_file", "") for s in diar_segments if s.get("segment_file")]
        enriched = transcribe_all_speakers(diar_segments, _get_whisper(), language=language)
        for s in enriched:
            s.pop("segment_file", None)
        speakers = sorted({s["speaker"] for s in enriched})
        full_text = " ".join(s.get("transcription", "") for s in enriched).strip()
        duration = round(max((s.get("end", 0.0) for s in enriched), default=0.0), 2)
        word_count = len(full_text.split()) if full_text else 0
        return JSONResponse({
            "filename": safe_name,
            "engine": "local_diarized",
            "task": "transcribe",
            "language": language,
            "is_rtl": False,
            "duration_sec": duration,
            "word_count": word_count,
            "speaking_pace_wpm": round((word_count / duration) * 60.0, 1) if duration > 0.5 else 0.0,
            "transcription": full_text,
            "segments": enriched,
            "diarized": True,
            "num_speakers": len(speakers),
            "speakers": speakers,
        })
    finally:
        _cleanup(raw_path, wav_path, *seg_paths)


@app.post("/report")
def generate_pdf_report(payload: ReportPayload):
    """Stream an in-memory Warm Editorial diagnostic PDF (zero disk writes)."""
    if not HAS_REPORT:
        return JSONResponse({"error": "PDF generation dependency (reportlab) is not installed."}, status_code=501)

    from report import generate_report_bytes

    merged_features = {**payload.all_features, **payload.key_features}
    explanation = payload.explanation or explain_all(merged_features, payload.classification)

    pdf_bytes, download_name = generate_report_bytes(
        features=merged_features,
        classification=payload.classification,
        explanation=explanation,
        transcript_segments=payload.transcript_segments,
        audio_filename=payload.filename,
        total_features=TOTAL_FEATURES,
    )
    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{download_name}"'},
    )


# ── Optional local training console (gated in production) ────
_training_status = {"status": "idle", "message": "Idle.", "progress": 1.0}


def _require_training_enabled() -> None:
    if not ENABLE_TRAINING:
        raise HTTPException(
            status_code=403,
            detail="Training endpoints are disabled on this deployment. Set SPEAKSENSE_ENABLE_TRAINING=true locally.",
        )


def _train_worker() -> None:
    global _training_status
    _training_status = {"status": "running", "message": "Preprocessing audio samples…", "progress": 0.25}
    try:
        from pipeline import run_training_pipeline
        from preprocess import preprocess_dataset
        preprocess_dataset("datasets/audio_samples", "datasets/processed")
        _training_status = {"status": "running", "message": "Extracting features & training ensembles…", "progress": 0.65}
        run_training_pipeline("datasets/processed", extra_dir="datasets/augmented")
        _training_status = {"status": "idle", "message": "Models trained successfully.", "progress": 1.0}
    except Exception as exc:
        log.exception("Training failed")
        _training_status = {"status": "error", "message": f"Training failed: {exc}", "progress": 0.0}


@app.post("/train/run")
def trigger_training():
    _require_training_enabled()
    if _training_status["status"] == "running":
        raise HTTPException(status_code=409, detail="Training job already active.")
    threading.Thread(target=_train_worker, daemon=True).start()
    return {"message": "Training initiated."}


@app.get("/train/status")
def get_training_status():
    return _training_status


@app.get("/train/info")
def get_train_info():
    models_dir = ROOT_DIR / "models"
    return {
        "training_enabled": ENABLE_TRAINING,
        "models": {
            task: {"exists": (models_dir / f"{task}_model.pkl").exists()}
            for task in ("age_classification", "gender_classification", "typicality_classification")
        },
    }
