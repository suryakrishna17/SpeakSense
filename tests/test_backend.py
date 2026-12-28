"""Comprehensive backend verification suite for SpeakSense v3.

Run: python tests/test_backend.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient

import api
from classification import heuristic_classification
from explainability import compute_voice_quality_index
from feature_extraction import ALL_FEATURE_NAMES, TOTAL_FEATURES, assess_recording_quality
from report import sanitize_filename
from transcription import is_valid_language_code


def test_catalogue_matches_count():
    assert TOTAL_FEATURES == len(ALL_FEATURE_NAMES)
    assert TOTAL_FEATURES == 86, f"Expected 86 features, got {TOTAL_FEATURES}"


def test_sanitize_filename():
    assert sanitize_filename("../../etc/passwd.wav") == "passwd"
    assert sanitize_filename(r"C:\secret\clip #1.m4a") == "clip_1"
    assert sanitize_filename("") == "analysis"


def test_language_code_validation():
    assert is_valid_language_code("auto")
    assert is_valid_language_code("en")
    assert is_valid_language_code("kn")
    assert is_valid_language_code("ar")
    assert is_valid_language_code("ja")
    assert not is_valid_language_code("english")
    assert not is_valid_language_code("../")


def test_recording_quality_and_voice_index():
    poor = assess_recording_quality({
        "estimated_snr_db": 5.0,
        "clipping_ratio": 0.02,
        "total_duration_sec": 0.8,
        "voiced_fraction": 0.05,
    })
    assert poor["grade"] == "poor"
    assert len(poor["issues"]) >= 3

    good = assess_recording_quality({
        "estimated_snr_db": 28.0,
        "clipping_ratio": 0.0,
        "total_duration_sec": 8.0,
        "voiced_fraction": 0.72,
    })
    assert good["grade"] == "good"
    assert good["score"] >= 85

    vqi = compute_voice_quality_index({
        "jitter_local_pct": 0.4,
        "shimmer_local_db": 0.18,
        "hnr_mean_db": 24.0,
        "voiced_fraction": 0.72,
        "f0_iqr_hz": 45.0,
        "f0_median_hz": 180.0,
        "f2_std_hz": 380.0,
        "syllable_rate_hz": 4.2,
        "estimated_snr_db": 26.0,
    })
    assert vqi["overall"] >= 75
    assert vqi["band"] == "strong"


def test_unvoiced_heuristic_returns_unknown():
    res = heuristic_classification({"f0_median_hz": 0.0, "f0_mean_hz": 0.0, "voiced_fraction": 0.0, "total_duration_sec": 3.0})
    assert res["age"]["prediction"] == "unknown"
    assert res["gender"]["prediction"] == "unknown"
    assert res["typicality"]["prediction"] == "unknown"


def test_rate_limiter():
    lim = api._RateLimiter()
    assert lim.allow("test-ip", 2, 60.0)[0] is True
    assert lim.allow("test-ip", 2, 60.0)[0] is True
    allowed, retry = lim.allow("test-ip", 2, 60.0)
    assert allowed is False
    assert retry >= 1


def test_api_endpoints_end_to_end():
    client = TestClient(api.app)

    # Health, security headers & request correlation
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["total_features"] == TOTAL_FEATURES
    assert r.headers.get("x-content-type-options") == "nosniff"
    assert r.headers.get("x-frame-options") == "DENY"
    assert r.headers.get("x-request-id")

    # Languages endpoint
    langs = client.get("/languages")
    assert langs.status_code == 200
    assert langs.json()["default"] == "auto"
    assert langs.json()["accepts_any_iso2"] is True
    assert len(langs.json()["languages"]) >= 25

    # Catalogue endpoint
    cat = client.get("/features/catalogue")
    assert cat.status_code == 200
    assert cat.json()["total_features"] == TOTAL_FEATURES

    # Demo sample endpoint
    sample_path = ROOT / "sample.wav"
    assert sample_path.exists()
    demo = client.get("/demo/sample")
    assert demo.status_code == 200
    assert len(demo.content) > 1000

    # Full analysis on sample.wav
    with open(sample_path, "rb") as fh:
        an = client.post("/analyze", files={"file": ("sample.wav", fh, "audio/wav")})
    assert an.status_code == 200, an.text
    body = an.json()
    assert len(body["all_features"]) == TOTAL_FEATURES
    assert len(body["mfccs"]) == 13
    assert len(body["contours"]["times_sec"]) == len(body["contours"]["f0_hz"])
    assert body["model_mode"] == "ensemble_ml", f"Expected ensemble_ml, got {body['model_mode']}"
    assert body["recording_quality"]["grade"] in ("good", "fair", "poor")
    assert 0 <= body["voice_quality_index"]["overall"] <= 100
    assert body["all_features"]["shimmer_local_db"] > 0.05
    assert body["all_features"]["hnr_mean_db"] > 0.0
    assert body["all_features"]["jitter_local_pct"] > 0.0
    assert body["all_features"]["f0_median_hz"] > 0.0

    # Model metrics card endpoint
    mm = client.get("/models/metrics")
    assert mm.status_code == 200
    assert mm.json()["available"] is True
    assert "gender_classification" in mm.json()["models"]

    # In-memory PDF report generation
    pdf_resp = client.post("/report", json={
        "filename": body["filename"],
        "classification": body["classification"],
        "key_features": body["key_features"],
        "all_features": body["all_features"],
        "explanation": body["explanation"],
        "transcript_segments": [
            {"speaker": "speaker-1", "start": 0.0, "end": 1.2, "transcription": "Hello world."}
        ],
    })
    assert pdf_resp.status_code == 200, pdf_resp.text
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF")

    # Training endpoints disabled by default
    tr = client.post("/train/run")
    assert tr.status_code == 403

    # Unsupported extension & extensionless uploads rejected cleanly
    bad = client.post("/analyze", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert bad.status_code == 415
    no_ext = client.post("/analyze", files={"file": ("blob", b"hello", "application/octet-stream")})
    assert no_ext.status_code == 415

    # Invalid audio content with .wav extension returns 422, not 500
    fake_wav = client.post("/analyze", files={"file": ("fake.wav", b"not real audio bytes", "audio/wav")})
    assert fake_wav.status_code == 422

    # Security headers: Request-ID sanitization & Cache-Control: no-store
    bad_id = client.get("/health", headers={"X-Request-ID": "bad header with spaces & $$$" + "a" * 80})
    assert bad_id.status_code == 200
    sanitized_id = bad_id.headers.get("x-request-id", "")
    assert sanitized_id and len(sanitized_id) <= 64 and " " not in sanitized_id
    assert an.headers.get("cache-control") == "no-store"
    assert pdf_resp.headers.get("cache-control") == "no-store"
    assert r.json()["limits"]["rate_limit_transcribe_per_min"] == api.RATE_LIMIT_TRANSCRIBE_PER_MIN

    # Oversized ReportPayload rejected with 422
    huge_report = client.post("/report", json={
        "filename": "test.wav",
        "classification": {"age": {"prediction": "adult"}},
        "transcript_segments": [{"text": "x"}] * 105,
    })
    assert huge_report.status_code == 422

    # Sanitized upload filename echoed (no path traversal)
    assert body["filename"] == "sample.wav"


def test_request_id_and_client_ip_hardening():
    assert api._sanitize_request_id("abc-123_XYZ.9") == "abc-123_XYZ.9"
    assert api._sanitize_request_id("bad\r\nInjected: 1") != "bad\r\nInjected: 1"
    assert api._sanitize_request_id("x" * 100) != "x" * 100
    assert api._sanitize_display_filename("../../evil\r\nclip.wav") == "evilclip.wav"
    assert api._parse_ip("203.0.113.10") == "203.0.113.10"
    assert api._parse_ip("not-an-ip-spoof") is None


if __name__ == "__main__":
    os.chdir(ROOT)
    tests = [
        test_catalogue_matches_count,
        test_sanitize_filename,
        test_language_code_validation,
        test_recording_quality_and_voice_index,
        test_unvoiced_heuristic_returns_unknown,
        test_rate_limiter,
        test_request_id_and_client_ip_hardening,
        test_api_endpoints_end_to_end,
    ]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\nAll {len(tests)} backend checks passed.")
