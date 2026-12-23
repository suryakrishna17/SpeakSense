"""Dual-engine speech transcription for SpeakSense.

Supports:
  1. Groq Whisper API (default in cloud/Render deployments — zero local RAM,
     fast Kannada/English/Hindi/Tamil/Telugu transcription via GROQ_API_KEY).
  2. Local faster-whisper fallback (when installed locally and no Groq key is set).
"""

from __future__ import annotations

import json
import mimetypes
import os
import urllib.error
import urllib.request
import uuid

GROQ_TRANSCRIBE_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
DEFAULT_GROQ_MODEL = os.environ.get("SPEAKSENSE_GROQ_MODEL", "whisper-large-v3-turbo")

SUPPORTED_LANGUAGES = {
    "kn": "Kannada",
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "auto": "Auto-detect",
}


def transcribe_via_groq(
    audio_path: str,
    api_key: str,
    language: str = "kn",
    model: str = DEFAULT_GROQ_MODEL,
) -> dict:
    """Transcribe an audio file using Groq's OpenAI-compatible Whisper API.

    Uses only Python stdlib (no extra SDK dependency) to keep Render deploys lean.
    """
    filename = os.path.basename(audio_path)
    content_type = mimetypes.guess_type(filename)[0] or "audio/wav"
    with open(audio_path, "rb") as fh:
        file_bytes = fh.read()

    boundary = f"----SpeakSense{uuid.uuid4().hex}"
    body = bytearray()

    def add_field(name: str, value: str) -> None:
        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        body.extend(f"{value}\r\n".encode("utf-8"))

    add_field("model", model)
    add_field("response_format", "verbose_json")
    if language and language != "auto":
        add_field("language", language)

    body.extend(f"--{boundary}\r\n".encode("utf-8"))
    body.extend(
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode("utf-8")
    )
    body.extend(f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"))
    body.extend(file_bytes)
    body.extend(f"\r\n--{boundary}--\r\n".encode("utf-8"))

    req = urllib.request.Request(
        GROQ_TRANSCRIBE_URL,
        data=bytes(body),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "SpeakSense/2.0",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")[:300]
        raise RuntimeError(f"Groq Whisper API error ({exc.code}): {detail}") from exc

    raw_segments = payload.get("segments") or []
    segments = [
        {
            "speaker": "speaker-1",
            "start": round(float(s.get("start", 0.0)), 2),
            "end": round(float(s.get("end", 0.0)), 2),
            "duration": round(max(0.0, float(s.get("end", 0.0)) - float(s.get("start", 0.0))), 2),
            "transcription": (s.get("text") or "").strip(),
        }
        for s in raw_segments
        if (s.get("text") or "").strip()
    ]

    full_text = (payload.get("text") or "").strip()
    if not segments and full_text:
        segments = [{
            "speaker": "speaker-1",
            "start": 0.0,
            "end": round(float(payload.get("duration") or 0.0), 2),
            "duration": round(float(payload.get("duration") or 0.0), 2),
            "transcription": full_text,
        }]

    return {
        "engine": "groq",
        "model": model,
        "language": payload.get("language") or language,
        "transcription": full_text,
        "segments": segments,
    }


def load_whisper_model(model_size: str = "medium", device: str = "auto"):
    """Load local faster-whisper model (optional local/GPU installs only)."""
    from faster_whisper import WhisperModel

    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    compute_type = "float16" if device == "cuda" else "int8"
    return WhisperModel(model_size, device=device, compute_type=compute_type)


def transcribe_segment(audio_path: str, model, language: str = "kn") -> list[dict]:
    """Transcribe a single audio segment using a local faster-whisper model."""
    lang_arg = None if language == "auto" else language
    segments, _ = model.transcribe(
        audio_path,
        language=lang_arg,
        beam_size=5,
        word_timestamps=False,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )
    return [
        {
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "duration": round(max(0.0, seg.end - seg.start), 2),
            "text": seg.text.strip(),
        }
        for seg in segments
        if seg.text.strip()
    ]


def transcribe_all_speakers(
    diarization_segments: list[dict],
    model,
    language: str = "kn",
) -> list[dict]:
    enriched = []
    for seg in diarization_segments:
        seg_path = seg.get("segment_file")
        if not seg_path or not os.path.exists(seg_path):
            seg["transcription"] = ""
            enriched.append(seg)
            continue
        try:
            chunks = transcribe_segment(seg_path, model, language=language)
            seg["transcription"] = " ".join(c["text"] for c in chunks)
            seg["word_chunks"] = chunks
        except Exception:
            seg["transcription"] = ""
            seg["word_chunks"] = []
        enriched.append(seg)
    return enriched
