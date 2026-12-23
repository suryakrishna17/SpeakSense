"""SpeakSense v2 FastAPI backend.

Optimized for lean cloud hosting (Render Free 512 MB RAM) with optional
Groq Whisper API transcription and local ML/diarization fallbacks.
"""

from __future__ import annotations

import importlib.util
import io
import logging
import os
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

# Ensure Numba (used by librosa) always has a writable cache directory on read-only hosts/containers
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "speaksense_numba_cache"))

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from classification import classify_speaker
from explainability import explain_all
from feature_extraction import (
    ALL_FEATURE_NAMES,
    FEATURE_CATALOGUE,
    TOTAL_FEATURES,
    extract_all_features,
)
from preprocess import normalize_to_temp_wav
from transcription import SUPPORTED_LANGUAGES, transcribe_via_groq

# ── Configuration ────────────────────────────────────────────
MAX_UPLOAD_MB = int(os.environ.get("SPEAKSENSE_MAX_UPLOAD_MB", "25"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.environ.get("SPEAKSENSE_GROQ_MODEL", "whisper-large-v3-turbo").strip()
WHISPER_MODEL = os.environ.get("SPEAKSENSE_WHISPER_MODEL", "medium").strip()
HF_TOKEN = os.environ.get("HUGGINGFACE_TOKEN", "").strip()
ENABLE_TRAINING = os.environ.get("SPEAKSENSE_ENABLE_TRAINING", "false").lower() == "true"
CORS_ORIGINS = [
    o.strip() for o in os.environ.get("SPEAKSENSE_CORS_ORIGINS", "*").split(",") if o.strip()
]
LOG_LEVEL = os.environ.get("SPEAKSENSE_LOG_LEVEL", "INFO").upper()

ALLOWED_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".aac", ".mp4"}
DEMO_SAMPLE_PATH = ROOT_DIR / "sample.wav"

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
)
log = logging.getLogger("speaksense")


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
    return {
        "analyze": True,
        "report": HAS_REPORT,
        "transcribe": engine is not None,
        "transcription_engine": engine,
        "transcription_languages": SUPPORTED_LANGUAGES,
        "diarize": HAS_DIARIZATION and bool(HF_TOKEN),
        "training": ENABLE_TRAINING,
        "demo_sample": DEMO_SAMPLE_PATH.exists(),
    }


# ── Lazy local heavy models (only loaded on local/GPU hosts) ─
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


def save_upload_stream(file: UploadFile) -> str:
    """Validate and stream an upload to disk without blowing up RAM."""
    name = file.filename or "upload.wav"
    ext = Path(name).suffix.lower()
    if ext and ext not in ALLOWED_EXT:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXT))}",
        )

    fd, tmp_path = tempfile.mkstemp(prefix="speaksense_in_", suffix=ext or ".wav")
    total = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {MAX_UPLOAD_MB} MB upload limit.",
                    )
                out.write(chunk)
    except Exception:
        _cleanup(tmp_path)
        raise

    if total == 0:
        _cleanup(tmp_path)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    log.info("Accepted upload '%s' (%.1f KB)", name, total / 1024)
    return tmp_path


def _extract_key_features(features: dict) -> dict:
    return {
        "f0_mean_hz": round(float(features.get("f0_mean_hz", 0)), 2),
        "f0_std_hz": round(float(features.get("f0_std_hz", 0)), 2),
        "jitter_local_pct": round(float(features.get("jitter_local_pct", 0)), 4),
        "shimmer_local_db": round(float(features.get("shimmer_local_db", 0)), 4),
        "hnr_mean_db": round(float(features.get("hnr_mean_db", 0)), 2),
        "voiced_fraction": round(float(features.get("voiced_fraction", 0)), 4),
        "pause_count": int(features.get("pause_count", 0)),
        "speech_rate_approx": round(float(features.get("speech_rate_approx", 0)), 4),
        "f1_mean_hz": round(float(features.get("f1_mean_hz", 0)), 2),
        "f2_mean_hz": round(float(features.get("f2_mean_hz", 0)), 2),
        "spectral_centroid_mean": round(float(features.get("spectral_centroid_mean", 0)), 2),
        "total_duration_sec": round(float(features.get("total_duration_sec", 0)), 2),
    }


def _run_analysis(raw_path: str, filename: str) -> dict:
    t0 = time.perf_counter()
    wav_path = None
    try:
        wav_path, y, sr = normalize_to_temp_wav(raw_path)
        extracted = extract_all_features(wav_path, y=y, sr=sr, include_contours=True)
        features = extracted["features"]
        classification = classify_speaker(features)
        explanation = explain_all(features, classification)

        all_features = {
            k: features.get(k, 0.0) for k in ALL_FEATURE_NAMES
        }
        mfccs = [round(float(features.get(f"mfcc_{i}_mean", 0)), 4) for i in range(1, 14)]
        mode = classification.get("mode", "clinical_heuristic")

        return {
            "filename": filename,
            "classification": {
                "age": classification["age"],
                "gender": classification["gender"],
                "typicality": classification["typicality"],
                "mode": mode,
                "summary": classification["summary"],
            },
            "explanation": explanation,
            "key_features": _extract_key_features(features),
            "all_features": all_features,
            "mfccs": mfccs,
            "contours": extracted["contours"],
            "model_mode": mode,
            "model_note": (
                "Predictions generated by the trained RF + XGBoost + SVM soft-voting ensemble."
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
    filename: str = "analysis.wav"
    classification: dict
    key_features: dict = Field(default_factory=dict)
    all_features: dict = Field(default_factory=dict)
    transcript_segments: list[dict] = Field(default_factory=list)
    explanation: dict | None = None


# ── App & Lifecycle ──────────────────────────────────────────
@asynccontextmanager
async def lifespan(_app: FastAPI):
    log.info("SpeakSense API v2.0 ready | capabilities=%s", capabilities())
    yield


app = FastAPI(
    title="SpeakSense API",
    description="Clinical Speech Diagnostic & Acoustic Telemetry Engine",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def timing_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-ms"] = f"{elapsed_ms:.0f}"
    if request.url.path not in ("/health", "/"):
        log.info("%s %s -> %s (%.0f ms)", request.method, request.url.path, response.status_code, elapsed_ms)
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
        "version": "2.0.0",
        "description": "Clinical Speech Diagnostic & Acoustic Telemetry Engine",
        "capabilities": capabilities(),
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": "2.0.0",
        "total_features": TOTAL_FEATURES,
        "capabilities": capabilities(),
        "limits": {"max_upload_mb": MAX_UPLOAD_MB},
    }


@app.get("/features/catalogue")
def feature_catalogue():
    return {
        "total_features": TOTAL_FEATURES,
        "categories": FEATURE_CATALOGUE,
    }


@app.get("/demo/sample")
def demo_sample():
    """Serve bundled sample.wav so deployed visitors can test instantly."""
    if not DEMO_SAMPLE_PATH.exists():
        raise HTTPException(status_code=404, detail="Demo sample audio not found on server.")
    return FileResponse(DEMO_SAMPLE_PATH, media_type="audio/wav", filename="speaksense_demo.wav")


@app.post("/analyze")
def analyze_audio(file: UploadFile = File(...)):
    """Normalize uploaded audio, extract 75 features + contours, classify & explain.

    Defined as a sync handler so FastAPI runs CPU-heavy acoustic DSP in a worker thread.
    """
    raw_path = save_upload_stream(file)
    try:
        return JSONResponse(_run_analysis(raw_path, file.filename or "recording.wav"))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        _cleanup(raw_path)


@app.post("/transcribe")
def transcribe_audio(file: UploadFile = File(...), language: str = "kn"):
    """Transcribe speech using Groq Whisper API (preferred) or local faster-whisper."""
    engine = transcription_engine()
    if engine is None:
        return JSONResponse(
            {"error": "Transcription is not configured on this server (set GROQ_API_KEY or install faster-whisper)."},
            status_code=503,
        )
    if language not in SUPPORTED_LANGUAGES:
        language = "auto"

    raw_path = save_upload_stream(file)
    wav_path = None
    try:
        wav_path, _, _ = normalize_to_temp_wav(raw_path, max_duration_sec=180)
        if engine == "groq":
            out = transcribe_via_groq(wav_path, GROQ_API_KEY, language=language, model=GROQ_MODEL)
            return JSONResponse({"filename": file.filename, "diarized": False, "num_speakers": 1, **out})

        from transcription import transcribe_segment
        model = _get_whisper()
        chunks = transcribe_segment(wav_path, model, language=language)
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
            "filename": file.filename,
            "engine": "local",
            "model": WHISPER_MODEL,
            "language": language,
            "transcription": " ".join(c["text"] for c in chunks),
            "segments": segments,
            "diarized": False,
            "num_speakers": 1,
        })
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)
    finally:
        _cleanup(raw_path, wav_path)


@app.post("/transcribe/diarized")
def transcribe_diarized_audio(file: UploadFile = File(...), language: str = "kn"):
    """Speaker-diarized transcription when pyannote + HF_TOKEN are available, else single-speaker."""
    if not (HAS_DIARIZATION and HF_TOKEN and HAS_LOCAL_WHISPER):
        return transcribe_audio(file=file, language=language)

    raw_path = save_upload_stream(file)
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
        return JSONResponse({
            "filename": file.filename,
            "engine": "local_diarized",
            "language": language,
            "transcription": " ".join(s.get("transcription", "") for s in enriched).strip(),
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
    models_status = {}
    for task in ("age_classification", "gender_classification", "typicality_classification"):
        p = models_dir / f"{task}_model.pkl"
        models_status[task] = {"exists": p.exists()}
    return {
        "training_enabled": ENABLE_TRAINING,
        "models": models_status,
    }
