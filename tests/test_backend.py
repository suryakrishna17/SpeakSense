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
from scaling import AnalysisCache, ConcurrencyGate, MetricsRegistry, constant_time_token_match
from store import authenticate_tenant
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

    # Extended screening block (fatigue, disfluency, emotion, Parkinson's research)
    ext = body.get("extended_screening") or {}
    assert "fatigue_risk" in ext and ext["fatigue_risk"]["level"] in ("low", "moderate", "elevated", "unmeasured")
    assert "disfluency" in ext and ext["disfluency"]["level"] in ("low", "moderate", "elevated", "unmeasured")
    assert ext["emotion"]["available"] is True
    assert ext["parkinsons_research"]["available"] is True
    assert ext["parkinsons_research"]["research_only"] is True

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

    # Second identical upload hits SHA-256 analysis cache & preserves caller filename
    with open(sample_path, "rb") as fh:
        an_hit = client.post("/analyze", files={"file": ("renamed.wav", fh, "audio/wav")})
    assert an_hit.status_code == 200
    assert an_hit.headers.get("x-cache") == "HIT"
    assert an_hit.json()["filename"] == "renamed.wav"

    # Readiness probe & Prometheus metrics endpoint
    rd = client.get("/ready")
    assert rd.status_code == 200
    assert rd.json()["ready"] is True
    assert rd.json()["queue_mode"] == "local_pool"

    met = client.get("/metrics")
    assert met.status_code == 200
    assert "speaksense_requests_total" in met.text
    assert "speaksense_cache_hits_total" in met.text

    # Optional METRICS_TOKEN enforcement
    prev_tok = api.METRICS_TOKEN
    try:
        api.METRICS_TOKEN = "metrics-secret"
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get("/metrics", headers={"Authorization": "Bearer metrics-secret"}).status_code == 200
    finally:
        api.METRICS_TOKEN = prev_tok

    # Async job submission + polling (clear cache first to test full 202 -> completed path)
    api._cache._mem.clear()
    with open(sample_path, "rb") as fh:
        sub = client.post("/v2/jobs/analyze", files={"file": ("async_sample.wav", fh, "audio/wav")})
    assert sub.status_code == 202, sub.text
    job_id = sub.json()["job_id"]
    assert client.get("/v2/jobs/bad-id!").status_code == 400
    import time as _t
    job_state = None
    for _ in range(50):
        poll = client.get(f"/v2/jobs/{job_id}")
        assert poll.status_code == 200
        job_state = poll.json()
        if job_state["status"] in ("completed", "failed"):
            break
        _t.sleep(0.1)
    assert job_state and job_state["status"] == "completed", job_state
    assert len(job_state["result"]["all_features"]) == TOTAL_FEATURES

    # Multi-tenant store cleanly disabled without DATABASE_URL
    assert client.get("/v2/screenings").status_code == 503


def test_scaling_primitives():
    # LRU cache hit, miss, and bounded eviction
    cache = AnalysisCache(redis_client=None, ttl_sec=60, max_items=2)
    assert cache.get("a") is None
    cache.set("a", {"v": 1})
    cache.set("b", {"v": 2})
    assert cache.get("a") == {"v": 1}  # touches 'a', making 'b' oldest
    cache.set("c", {"v": 3})
    assert cache.get("b") is None
    assert cache.get("a") == {"v": 1}
    assert cache.get("c") == {"v": 3}

    # Concurrency gate load shedding
    gate = ConcurrencyGate(max_concurrent=1, wait_timeout_sec=0.05)
    assert gate.acquire() is True
    assert gate.active == 1
    assert gate.acquire() is False
    gate.release()
    assert gate.active == 0

    # Prometheus metrics exposition
    reg = MetricsRegistry()
    reg.inc("cache_hits_total", 3)
    reg.observe("analysis_feat_ms", 420.5)
    text = reg.render_prometheus({"active_analyses": 1.0})
    assert "speaksense_cache_hits_total 3" in text
    assert "speaksense_analysis_feat_ms_count 1" in text
    assert "speaksense_active_analyses 1.0" in text

    # Constant-time tokens & tenant isolation
    assert constant_time_token_match("secret-tok", "secret-tok") is True
    assert constant_time_token_match("wrong", "secret-tok") is False
    t1 = authenticate_tenant("key-alpha", ["key-alpha", "key-beta"])
    t2 = authenticate_tenant("key-beta", ["key-alpha", "key-beta"])
    assert t1 and t2 and t1 != t2
    assert authenticate_tenant("bad-key", ["key-alpha", "key-beta"]) is None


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
        test_scaling_primitives,
        test_request_id_and_client_ip_hardening,
        test_api_endpoints_end_to_end,
    ]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\nAll {len(tests)} backend checks passed.")
