"""Acoustic feature extraction and contour telemetry for SpeakSense.

Extracts a clean, JSON-safe feature vector covering:
  - MFCCs (39): 13 means + 13 stds + 13 delta means
  - Pitch / F0 (5): mean, std, min, max, range
  - Jitter (3): local %, RAP %, PPQ5 %
  - Shimmer (3): local dB, APQ3 %, APQ5 %
  - Voice Clarity (1): HNR dB
  - Spectral (13): centroid mean/std, bandwidth, rolloff, ZCR mean/std, 7 contrast bands
  - Formants (3): F1, F2, F3 mean Hz
  - Energy / RMS (3): mean, std, max
  - Temporal (5): pause_count, voiced_duration_sec, total_duration_sec, voiced_fraction, speech_rate_approx

Also extracts downsampled time-series contours (pitch track, energy envelope,
waveform peaks) so the frontend can render interactive clinical plots directly
without shipping raw multi-megabyte audio frames.
"""

from __future__ import annotations

import math
import warnings

import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call

warnings.filterwarnings("ignore")

FEATURE_CATALOGUE: dict[str, dict] = {
    "MFCCs": {
        "description": "Mel-Frequency Cepstral Coefficients capture the spectral envelope and vocal timbre.",
        "features": [
            *[f"mfcc_{i}_mean" for i in range(1, 14)],
            *[f"mfcc_{i}_std" for i in range(1, 14)],
            *[f"mfcc_delta_{i}_mean" for i in range(1, 14)],
        ],
        "unit": "cepstral coeff.",
        "relevance": "Primary timbral signature for speaker identity, age group, and vocal tract shape.",
        "count": 39,
    },
    "Pitch (F0)": {
        "description": "Fundamental frequency statistics of vocal fold vibration estimated via Praat autocorrelation.",
        "features": ["f0_mean_hz", "f0_std_hz", "f0_min_hz", "f0_max_hz", "f0_range_hz"],
        "unit": "Hz",
        "relevance": "Typical ranges: Adult male ~85–180 Hz, adult female ~165–255 Hz, child ~250–400 Hz.",
        "count": 5,
    },
    "Jitter": {
        "description": "Cycle-to-cycle frequency perturbation measuring pitch period instability.",
        "features": ["jitter_local_pct", "jitter_rap_pct", "jitter_ppq5_pct"],
        "unit": "%",
        "relevance": "Elevated in dysarthria, vocal tremor, or neurological speech disorders. Screening cutoff: >1.04%.",
        "count": 3,
    },
    "Shimmer": {
        "description": "Cycle-to-cycle amplitude perturbation measuring loudness roughness and breathiness.",
        "features": ["shimmer_local_db", "shimmer_apq3_pct", "shimmer_apq5_pct"],
        "unit": "dB / %",
        "relevance": "Elevated shimmer reflects unstable glottal closure. Local dB screening cutoff: >0.35 dB.",
        "count": 3,
    },
    "Harmonics-to-Noise Ratio": {
        "description": "Ratio of periodic harmonic energy to turbulent noise in the voice signal.",
        "features": ["hnr_mean_db"],
        "unit": "dB",
        "relevance": "Higher HNR indicates clearer phonation. Values below 15–20 dB suggest hoarseness or breathiness.",
        "count": 1,
    },
    "Spectral Features": {
        "description": "Frequency-domain distribution describing voice brightness, spread, and harmonic contrast.",
        "features": [
            "spectral_centroid_mean",
            "spectral_centroid_std",
            "spectral_bandwidth_mean",
            "spectral_rolloff_mean",
            "zcr_mean",
            "zcr_std",
            *[f"spectral_contrast_band{i}_mean" for i in range(1, 8)],
        ],
        "unit": "Hz / dB",
        "relevance": "Captures articulation clarity, sibilance, and energy distribution across frequency bands.",
        "count": 13,
    },
    "Formants": {
        "description": "First three vocal-tract resonance frequencies estimated via Praat Burg LPC.",
        "features": ["f1_mean_hz", "f2_mean_hz", "f3_mean_hz"],
        "unit": "Hz",
        "relevance": "Shorter vocal tracts (children, higher vowel openness) produce systematically higher formants.",
        "count": 3,
    },
    "Energy / RMS": {
        "description": "Root-mean-square loudness statistics across short analysis frames.",
        "features": ["rms_mean", "rms_std", "rms_max"],
        "unit": "norm. amp.",
        "relevance": "Reflects vocal projection, dynamic range, and prosodic stress control.",
        "count": 3,
    },
    "Temporal & Prosodic": {
        "description": "Timing, voicing ratio, and pause dynamics across the full utterance.",
        "features": [
            "pause_count",
            "voiced_duration_sec",
            "total_duration_sec",
            "voiced_fraction",
            "speech_rate_approx",
        ],
        "unit": "sec / count",
        "relevance": "Atypical speech often shows reduced voiced fraction, frequent pauses, and irregular pacing.",
        "count": 5,
    },
}

ALL_FEATURE_NAMES: list[str] = [
    name for cat in FEATURE_CATALOGUE.values() for name in cat["features"]
]
TOTAL_FEATURES: int = len(ALL_FEATURE_NAMES)


def _clean_float(val: object, ndigits: int = 6) -> float:
    """Convert numeric values safely to finite rounded floats for JSON."""
    try:
        num = float(val)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(num):
        return 0.0
    return round(num, ndigits)


def extract_mfcc_features(y: np.ndarray, sr: int) -> dict[str, float]:
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    # Guard very short clips where delta width exceeds frame count
    width = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 == 1 else mfcc.shape[1] - 1)
    if width >= 3:
        mfcc_delta = librosa.feature.delta(mfcc, width=width)
    else:
        mfcc_delta = np.zeros_like(mfcc)

    features: dict[str, float] = {}
    for i in range(13):
        features[f"mfcc_{i+1}_mean"] = _clean_float(np.mean(mfcc[i]))
        features[f"mfcc_{i+1}_std"] = _clean_float(np.std(mfcc[i]))
        features[f"mfcc_delta_{i+1}_mean"] = _clean_float(np.mean(mfcc_delta[i]))
    return features


def extract_pitch_and_praat_features(
    audio_path: str,
) -> tuple[dict[str, float], dict[str, float], np.ndarray, np.ndarray]:
    """Extract Pitch (F0), Jitter, Shimmer (in dB), HNR, and Formants in one Praat pass.

    Uses Praat's compiled C++ autocorrelation pitch tracker (the clinical SLP
    reference standard), which is orders of magnitude faster and leaner than
    librosa.pyin on fractional-vCPU cloud hosts (e.g., Render Free).

    Note: In Praat, "Get shimmer (local)" returns a dimensionless ratio (0–1),
    whereas "Get shimmer (local_dB)" returns decibels matching the 0.35 dB
    clinical cutoff.
    """
    pitch_defaults = {
        "f0_mean_hz": 0.0,
        "f0_std_hz": 0.0,
        "f0_min_hz": 0.0,
        "f0_max_hz": 0.0,
        "f0_range_hz": 0.0,
    }
    praat_defaults = {
        "jitter_local_pct": 0.0,
        "jitter_rap_pct": 0.0,
        "jitter_ppq5_pct": 0.0,
        "shimmer_local_db": 0.0,
        "shimmer_apq3_pct": 0.0,
        "shimmer_apq5_pct": 0.0,
        "hnr_mean_db": 0.0,
        "f1_mean_hz": 0.0,
        "f2_mean_hz": 0.0,
        "f3_mean_hz": 0.0,
    }
    empty_track = np.array([], dtype=np.float32)
    empty_flags = np.array([], dtype=bool)

    try:
        sound = parselmouth.Sound(audio_path)
    except Exception as exc:
        print(f"  Praat Sound load failed: {exc}")
        return pitch_defaults, praat_defaults, empty_track, empty_flags

    pitch_stats = dict(pitch_defaults)
    f0_arr = empty_track
    voiced_flags = empty_flags

    # Pitch (F0) contour via Praat Boersma autocorrelation
    try:
        pitch = sound.to_pitch(time_step=0.01, pitch_floor=50.0, pitch_ceiling=500.0)
        raw_f0 = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
        voiced_flags = raw_f0 > 0.0
        f0_arr = np.where(voiced_flags, raw_f0, np.nan)
        valid = raw_f0[voiced_flags]
        if valid.size > 0:
            pitch_stats = {
                "f0_mean_hz": _clean_float(np.mean(valid), 3),
                "f0_std_hz": _clean_float(np.std(valid), 3),
                "f0_min_hz": _clean_float(np.min(valid), 3),
                "f0_max_hz": _clean_float(np.max(valid), 3),
                "f0_range_hz": _clean_float(np.max(valid) - np.min(valid), 3),
            }
    except Exception as exc:
        print(f"  Pitch extraction failed: {exc}")

    feats = dict(praat_defaults)

    # Voice quality: jitter, shimmer (dB + APQ %), HNR
    try:
        point_process = call(sound, "To PointProcess (periodic, cc)", 75, 500)
        jitter_local = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        jitter_rap = call(point_process, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3)
        jitter_ppq5 = call(point_process, "Get jitter (ppq5)", 0, 0, 0.0001, 0.02, 1.3)

        shimmer_local_db = call(
            [sound, point_process], "Get shimmer (local_dB)", 0, 0, 0.0001, 0.02, 1.3, 1.6
        )
        shimmer_apq3 = call(
            [sound, point_process], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6
        )
        shimmer_apq5 = call(
            [sound, point_process], "Get shimmer (apq5)", 0, 0, 0.0001, 0.02, 1.3, 1.6
        )

        harmonicity = call(sound, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        hnr = call(harmonicity, "Get mean", 0, 0)

        feats.update({
            "jitter_local_pct": _clean_float(jitter_local * 100, 5),
            "jitter_rap_pct": _clean_float(jitter_rap * 100, 5),
            "jitter_ppq5_pct": _clean_float(jitter_ppq5 * 100, 5),
            "shimmer_local_db": _clean_float(shimmer_local_db, 5),
            "shimmer_apq3_pct": _clean_float(shimmer_apq3 * 100, 5),
            "shimmer_apq5_pct": _clean_float(shimmer_apq5 * 100, 5),
            "hnr_mean_db": _clean_float(hnr, 3),
        })
    except Exception as exc:
        print(f"  Voice quality extraction failed: {exc}")

    # Formants F1–F3 via Burg LPC
    try:
        formants = call(sound, "To Formant (burg)", 0, 5, 5500, 0.025, 50)
        duration = float(call(sound, "Get total duration"))
        step = max(0.01, duration / 400.0) if duration > 0 else 0.01

        f1_vals, f2_vals, f3_vals = [], [], []
        t = step
        while t < duration:
            f1 = call(formants, "Get value at time", 1, t, "Hertz", "Linear")
            f2 = call(formants, "Get value at time", 2, t, "Hertz", "Linear")
            f3 = call(formants, "Get value at time", 3, t, "Hertz", "Linear")
            if f1 and math.isfinite(f1):
                f1_vals.append(f1)
            if f2 and math.isfinite(f2):
                f2_vals.append(f2)
            if f3 and math.isfinite(f3):
                f3_vals.append(f3)
            t += step

        feats["f1_mean_hz"] = _clean_float(np.mean(f1_vals), 2) if f1_vals else 0.0
        feats["f2_mean_hz"] = _clean_float(np.mean(f2_vals), 2) if f2_vals else 0.0
        feats["f3_mean_hz"] = _clean_float(np.mean(f3_vals), 2) if f3_vals else 0.0
    except Exception as exc:
        print(f"  Formant extraction failed: {exc}")

    return pitch_stats, feats, f0_arr, voiced_flags


def extract_spectral_features(y: np.ndarray, sr: int) -> dict[str, float]:
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)[0]

    feats = {
        "spectral_centroid_mean": _clean_float(np.mean(centroid), 2),
        "spectral_centroid_std": _clean_float(np.std(centroid), 2),
        "spectral_bandwidth_mean": _clean_float(np.mean(bandwidth), 2),
        "spectral_rolloff_mean": _clean_float(np.mean(rolloff), 2),
        "zcr_mean": _clean_float(np.mean(zcr), 6),
        "zcr_std": _clean_float(np.std(zcr), 6),
    }
    for i in range(contrast.shape[0]):
        feats[f"spectral_contrast_band{i+1}_mean"] = _clean_float(np.mean(contrast[i]), 3)
    return feats


def extract_energy_and_temporal(
    y: np.ndarray, sr: int
) -> tuple[dict[str, float], dict[str, float], np.ndarray]:
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    energy = {
        "rms_mean": _clean_float(np.mean(rms), 6),
        "rms_std": _clean_float(np.std(rms), 6),
        "rms_max": _clean_float(np.max(rms), 6),
    }

    threshold = float(np.mean(rms)) * 0.3
    voiced = rms > threshold
    transitions = np.diff(voiced.astype(int))
    pause_count = int(np.sum(transitions == -1))

    hop_duration = 512 / sr
    voiced_duration = float(np.sum(voiced) * hop_duration)
    total_duration = float(len(y) / sr)

    temporal = {
        "pause_count": pause_count,
        "voiced_duration_sec": _clean_float(voiced_duration, 3),
        "total_duration_sec": _clean_float(total_duration, 3),
        "voiced_fraction": _clean_float(voiced_duration / total_duration, 4) if total_duration > 0 else 0.0,
        "speech_rate_approx": _clean_float(pause_count / total_duration, 4) if total_duration > 0 else 0.0,
    }
    return energy, temporal, rms


def build_contours(
    y: np.ndarray,
    sr: int,
    f0: np.ndarray,
    voiced_flag: np.ndarray,
    rms: np.ndarray,
    n_points: int = 120,
    n_wave: int = 160,
) -> dict:
    """Create compact downsampled time-series arrays for interactive browser plots."""
    duration = float(len(y) / sr) if sr > 0 else 0.0
    times_out = np.linspace(0.0, duration, n_points)

    # Pitch contour (None for unvoiced frames so chart breaks cleanly)
    n_frames = len(f0)
    f0_sampled: list[float | None] = []
    if n_frames > 0:
        f0_clean = np.where(voiced_flag & ~np.isnan(f0), f0, np.nan)
        for i in range(n_points):
            lo = int(i * n_frames / n_points)
            hi = max(lo + 1, int((i + 1) * n_frames / n_points))
            window = f0_clean[lo:hi]
            valid = window[~np.isnan(window)]
            f0_sampled.append(_clean_float(np.median(valid), 1) if len(valid) > 0 else None)
    else:
        f0_sampled = [None] * n_points

    # Energy envelope in dBFS relative to peak frame
    peak_rms = float(np.max(rms)) if len(rms) else 0.0
    eps = 1e-6
    rms_db = 20.0 * np.log10(np.maximum(rms, eps) / max(peak_rms, eps))
    rms_db = np.clip(rms_db, -60.0, 0.0)
    n_rms = len(rms_db)
    energy_sampled = [
        _clean_float(np.mean(rms_db[int(i * n_rms / n_points) : max(int(i * n_rms / n_points) + 1, int((i + 1) * n_rms / n_points))]), 1)
        for i in range(n_points)
    ]

    # Waveform peak envelope [0..1]
    n_samples = len(y)
    waveform: list[float] = []
    if n_samples > 0:
        for i in range(n_wave):
            lo = int(i * n_samples / n_wave)
            hi = max(lo + 1, int((i + 1) * n_samples / n_wave))
            waveform.append(_clean_float(np.max(np.abs(y[lo:hi])), 3))
    else:
        waveform = [0.0] * n_wave

    return {
        "duration_sec": _clean_float(duration, 3),
        "sample_rate": int(sr),
        "times_sec": [_clean_float(t, 2) for t in times_out],
        "f0_hz": f0_sampled,
        "energy_db": energy_sampled,
        "waveform": waveform,
    }


def extract_all_features(
    audio_path: str,
    y: np.ndarray | None = None,
    sr: int = 16000,
    include_contours: bool = False,
) -> dict:
    """Extract the full 75-feature acoustic vector (and optional plot contours)."""
    if y is None:
        y, sr = librosa.load(audio_path, sr=16000, mono=True)

    features: dict = {"filename": audio_path}
    features.update(extract_mfcc_features(y, sr))
    pitch_stats, praat_feats, f0, voiced_flag = extract_pitch_and_praat_features(audio_path)
    features.update(pitch_stats)
    features.update(praat_feats)
    features.update(extract_spectral_features(y, sr))
    energy, temporal, rms = extract_energy_and_temporal(y, sr)
    features.update(energy)
    features.update(temporal)

    if include_contours:
        return {
            "features": features,
            "contours": build_contours(y, sr, f0, voiced_flag, rms),
        }
    return features


def print_feature_catalogue() -> None:
    print(f"\nSpeakSense Acoustic Parameter Catalogue ({TOTAL_FEATURES} parameters)")
    print("=" * 64)
    for category, info in FEATURE_CATALOGUE.items():
        print(f"\n{category} ({info['count']}) — {info['unit']}")
        print(f"  {info['description']}")
        print(f"  Clinical relevance: {info['relevance']}")


if __name__ == "__main__":
    import sys

    print_feature_catalogue()
    if len(sys.argv) > 1:
        res = extract_all_features(sys.argv[1])
        for k, v in res.items():
            print(f"  {k}: {v}")
