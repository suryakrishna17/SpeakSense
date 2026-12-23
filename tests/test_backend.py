"""Focused backend self-checks for SpeakSense v2.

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
from feature_extraction import ALL_FEATURE_NAMES, TOTAL_FEATURES
from report import sanitize_filename


def test_catalogue_matches_count():
    assert TOTAL_FEATURES == len(ALL_FEATURE_NAMES)
    assert TOTAL_FEATURES == 75, f"Expected 75 features, got {TOTAL_FEATURES}"


def test_sanitize_filename():
    assert sanitize_filename("../../etc/passwd.wav") == "passwd"
    assert sanitize_filename("Patient Sample #1.m4a") == "Patient_Sample_1"
    assert sanitize_filename("") == "analysis"


def test_unvoiced_heuristic_returns_unknown():
    res = heuristic_classification({"f0_mean_hz": 0.0, "voiced_fraction": 0.0, "total_duration_sec": 3.0})
    assert res["age"]["prediction"] == "unknown"
    assert res["gender"]["prediction"] == "unknown"
    assert res["typicality"]["prediction"] == "unknown"


def test_api_endpoints_end_to_end():
    client = TestClient(api.app)

    # Health & catalogue
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["total_features"] == TOTAL_FEATURES

    cat = client.get("/features/catalogue")
    assert cat.status_code == 200
    assert cat.json()["total_features"] == TOTAL_FEATURES

    # Demo sample endpoint
    sample_path = ROOT / "sample.wav"
    assert sample_path.exists(), "sample.wav missing"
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
    assert len(body["contours"]["waveform"]) > 50
    assert body["model_mode"] in ("ensemble_ml", "clinical_heuristic")

    # Sanity check shimmer dB & HNR were actually extracted (not silently zeroed)
    shimmer = body["all_features"]["shimmer_local_db"]
    hnr = body["all_features"]["hnr_mean_db"]
    jitter = body["all_features"]["jitter_local_pct"]
    assert 0.05 < shimmer <= 10.0, f"Unexpected shimmer_local_db={shimmer}"
    assert hnr > 0.0, f"Expected positive HNR, got {hnr}"
    assert jitter > 0.0, f"Expected positive jitter, got {jitter}"

    # In-memory PDF report generation
    pdf_resp = client.post("/report", json={
        "filename": body["filename"],
        "classification": body["classification"],
        "key_features": body["key_features"],
        "all_features": body["all_features"],
        "explanation": body["explanation"],
        "transcript_segments": [
            {"speaker": "speaker-1", "start": 0.0, "end": 1.2, "transcription": "Hello test."}
        ],
    })
    assert pdf_resp.status_code == 200, pdf_resp.text
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF")

    # Training endpoints disabled by default
    tr = client.post("/train/run")
    assert tr.status_code == 403

    # Unsupported extension rejected cleanly
    bad = client.post("/analyze", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert bad.status_code == 415


if __name__ == "__main__":
    os.chdir(ROOT)
    tests = [
        test_catalogue_matches_count,
        test_sanitize_filename,
        test_unvoiced_heuristic_returns_unknown,
        test_api_endpoints_end_to_end,
    ]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\nAll {len(tests)} backend checks passed.")
