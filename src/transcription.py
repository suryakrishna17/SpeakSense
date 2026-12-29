"""Universal multilingual speech transcription & English translation engine.

Supports 99+ Whisper languages via:
  1. Groq Whisper API (default for cloud deploys — zero RAM, whisper-large-v3-turbo)
     Supports both transcription (original language) and translation (any language -> English).
  2. Local faster-whisper fallback when installed on local/GPU machines.
"""

from __future__ import annotations

import json
import mimetypes
import os
import random
import re
import time
import urllib.error
import urllib.request
import uuid

GROQ_TRANSCRIBE_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_TRANSLATE_URL = "https://api.groq.com/openai/v1/audio/translations"
DEFAULT_GROQ_MODEL = os.environ.get("SPEAKSENSE_GROQ_MODEL", "whisper-large-v3-turbo")
GROQ_TIMEOUT_SEC = int(os.environ.get("SPEAKSENSE_GROQ_TIMEOUT_SEC", "60"))

# Curated global + South Asian language picker (API also accepts any 2-letter ISO 639-1 code)
SUPPORTED_LANGUAGES: dict[str, str] = {
    "auto": "Auto-detect",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "pt": "Portuguese",
    "it": "Italian",
    "nl": "Dutch",
    "ru": "Russian",
    "ar": "Arabic",
    "zh": "Chinese (Mandarin)",
    "ja": "Japanese",
    "ko": "Korean",
    "hi": "Hindi",
    "kn": "Kannada",
    "ta": "Tamil",
    "te": "Telugu",
    "ml": "Malayalam",
    "mr": "Marathi",
    "bn": "Bengali",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "ur": "Urdu",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "th": "Thai",
    "id": "Indonesian",
    "pl": "Polish",
    "sv": "Swedish",
    "sw": "Swahili",
    "fa": "Persian",
    "he": "Hebrew",
    "uk": "Ukrainian",
    "el": "Greek",
}

RTL_LANGUAGES = {"ar", "ur", "fa", "he"}


def is_valid_language_code(code: str) -> bool:
    c = (code or "").strip().lower()
    return c == "auto" or (len(c) == 2 and c.isalpha())


def _post_groq_audio(
    url: str,
    audio_path: str,
    api_key: str,
    model: str,
    language: str | None = None,
    retries: int = 2,
) -> dict:
    raw_filename = os.path.basename(audio_path)
    filename = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_filename).strip("._") or "audio.wav"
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

    payload_bytes = bytes(body)
    last_err: Exception | None = None

    for attempt in range(retries + 1):
        req = urllib.request.Request(
            url,
            data=payload_bytes,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "User-Agent": "SpeakSense/3.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=GROQ_TIMEOUT_SEC) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")[:300]
            if api_key and api_key in detail:
                detail = detail.replace(api_key, "[REDACTED]")
            last_err = RuntimeError(f"Groq Whisper API error ({exc.code}): {detail}")
            if exc.code in (429, 502, 503, 504) and attempt < retries:
                time.sleep(0.8 * (2 ** attempt) + random.uniform(0.0, 0.4))
                continue
            raise last_err from exc
        except urllib.error.URLError as exc:
            last_err = RuntimeError(f"Network error contacting Groq Whisper API: {exc.reason}")
            if attempt < retries:
                time.sleep(0.8 * (2 ** attempt) + random.uniform(0.0, 0.4))
                continue
            raise last_err from exc

    raise last_err or RuntimeError("Groq Whisper API request failed.")


def _normalize_groq_response(payload: dict, engine_task: str, requested_lang: str, model: str) -> dict:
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
    duration = round(float(payload.get("duration") or 0.0), 2)
    if not segments and full_text:
        segments = [{
            "speaker": "speaker-1",
            "start": 0.0,
            "end": duration,
            "duration": duration,
            "transcription": full_text,
        }]

    detected_lang = str(payload.get("language") or requested_lang or "auto")
    word_count = len(full_text.split()) if full_text else 0
    wpm = round((word_count / duration) * 60.0, 1) if duration > 0.5 else 0.0

    return {
        "engine": "groq",
        "task": engine_task,
        "model": model,
        "language": detected_lang,
        "is_rtl": detected_lang.lower()[:2] in RTL_LANGUAGES or detected_lang.lower() in {"arabic", "urdu", "persian", "hebrew"},
        "duration_sec": duration,
        "word_count": word_count,
        "speaking_pace_wpm": wpm,
        "transcription": full_text,
        "segments": segments,
    }


def transcribe_via_groq(
    audio_path: str,
    api_key: str,
    language: str = "auto",
    model: str = DEFAULT_GROQ_MODEL,
) -> dict:
    payload = _post_groq_audio(
        GROQ_TRANSCRIBE_URL,
        audio_path=audio_path,
        api_key=api_key,
        model=model,
        language=language,
    )
    return _normalize_groq_response(payload, "transcribe", language, model)


def translate_via_groq(
    audio_path: str,
    api_key: str,
    model: str = DEFAULT_GROQ_MODEL,
) -> dict:
    """Translate any spoken language directly into English via Groq Whisper."""
    payload = _post_groq_audio(
        GROQ_TRANSLATE_URL,
        audio_path=audio_path,
        api_key=api_key,
        model=model,
        language=None,
    )
    return _normalize_groq_response(payload, "translate", "en", model)


def load_whisper_model(model_size: str = "medium", device: str = "auto"):
    from faster_whisper import WhisperModel

    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    return WhisperModel(model_size, device=device, compute_type=compute_type)


def transcribe_segment(audio_path: str, model, language: str = "auto") -> list[dict]:
    lang_arg = None if not language or language == "auto" else language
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
    language: str = "auto",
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
