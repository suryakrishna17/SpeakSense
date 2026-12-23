"""Acoustic feature extraction, contour telemetry, and recording quality gate.

Language-agnostic vocal tract physics (86 acoustic parameters):
  - MFCCs (39): 13 means + 13 stds + 13 delta means
  - Pitch / F0 (7): mean, median, iqr, std, min, max, range (Praat C++ autocorrelation)
  - Jitter (3): local %, RAP %, PPQ5 %
  - Shimmer (3): local dB (true Praat local_dB), APQ3 %, APQ5 %
  - Voice Clarity (1): HNR dB
  - Spectral (13): centroid mean/std, bandwidth, rolloff, ZCR mean/std, 7 contrast bands
  - Formants (5): F1/F2/F3 means + F1/F2 std (vowel space spread)
  - Energy & Signal Quality (6): RMS mean/std/max, energy entropy, estimated SNR dB, clipping ratio
  - Temporal & Prosodic (9): pause_count, avg/max pause duration, voiced_duration_sec,
    total_duration_sec, voiced_fraction, speech_rate_approx, syllable_rate_hz, articulation_rate_hz

Also produces compact downsampled contours for interactive browser plots and
a clinical recording quality gate (SNR, clipping, duration, voicing).
"""

from __future__ import annotations

import math
import warnings

import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.signal import find_peaks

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
        "relevance": "Language-independent timbral signature for speaker identity, age group, and vocal tract shape.",
        "count": 39,
    },
    "Pitch (F0)": {
        "description": "Fundamental frequency statistics via Praat C++ Boersma autocorrelation, including octave-jump-resistant median and IQR.",
        "features": [
            "f0_mean_hz",
            "f0_median_hz",
            "f0_iqr_hz",
            "f0_std_hz",
            "f0_min_hz",
            "f0_max_hz",
            "f0_range_hz",
        ],
        "unit": "Hz",
        "relevance": "Adult male ~85–180 Hz, adult female ~165–255 Hz, child ~250–400 Hz. Median/IQR resist glottal fry outliers.",
        "count": 7,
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
        "relevance": "Measured in true decibels (Praat local_dB). Screening cutoff: >0.35 dB.",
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
        "description": "First three vocal-tract resonance frequencies (Burg LPC) plus F1/F2 articulatory dispersion.",
        "features": ["f1_mean_hz", "f2_mean_hz", "f3_mean_hz", "f1_std_hz", "f2_std_hz"],
        "unit": "Hz",
        "relevance": "Higher means indicate shorter vocal tracts; low F1/F2 dispersion can reflect reduced articulatory range.",
        "count": 5,
    },
    "Energy & Signal Quality": {
        "description": "RMS loudness distribution, short-time energy entropy, estimated SNR, and clipping check.",
        "features": [
            "rms_mean",
            "rms_std",
            "rms_max",
            "energy_entropy",
            "estimated_snr_db",
            "clipping_ratio",
        ],
        "unit": "amp. / dB",
        "relevance": "Guards perturbation reliability by catching noisy, quiet, or clipped microphone captures.",
        "count": 6,
    },
    "Temporal & Prosodic": {
        "description": "Universal timing, pause structure, voicing ratio, and acoustic syllable-rate proxies (no language tokenizer required).",
        "features": [
            "pause_count",
            "avg_pause_duration_sec",
            "max_pause_duration_sec",
            "voiced_duration_sec",
            "total_duration_sec",
            "voiced_fraction",
            "speech_rate_approx",
            "syllable_rate_hz",
            "articulation_rate_hz",
        ],
        "unit": "sec / Hz",
        "relevance": "Works across all spoken languages. Atypical speech may exhibit slower syllable rate and prolonged pauses.",
        "count": 9,
    },
}

ALL_FEATURE_NAMES: list[str] = [
    name for cat in FEATURE_CATALOGUE.values() for name in cat["features"]
]
TOTAL_FEATURES: int = len(ALL_FEATURE_NAMES)


def _clean_float(val: object, ndigits: int = 6) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(num):
        return 0.0
    return round(num, ndigits)


def extract_mfcc_features(y: np.ndarray, sr: int) -> dict[str, float]:
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    width = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 == 1 else mfcc.shape[1] - 1)
    mfcc_delta = librosa.feature.delta(mfcc, width=width) if width >= 3 else np.zeros_like(mfcc)

    features: dict[str, float] = {}
    for i in range(13):
        features[f"mfcc_{i+1}_mean"] = _clean_float(np.mean(mfcc[i]))
        features[f"mfcc_{i+1}_std"] = _clean_float(np.std(mfcc[i]))
        features[f"mfcc_delta_{i+1}_mean"] = _clean_float(np.mean(mfcc_delta[i]))
    return features


def extract_pitch_and_praat_features(
    audio_path: str,
) -> tuple[dict[str, float], dict[str, float], np.ndarray, np.ndarray]:
    """Extract Pitch (F0), Jitter, Shimmer (local_dB), HNR, and Formants in one Praat pass."""
    pitch_defaults = {
        "f0_mean_hz": 0.0,
        "f0_median_hz": 0.0,
        "f0_iqr_hz": 0.0,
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
        "f1_std_hz": 0.0,
        "f2_std_hz": 0.0,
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

    # Pitch (F0) via Praat C++ Boersma autocorrelation
    try:
        pitch = sound.to_pitch(time_step=0.01, pitch_floor=50.0, pitch_ceiling=500.0)
        raw_f0 = np.asarray(pitch.selected_array["frequency"], dtype=np.float64)
        voiced_flags = raw_f0 > 0.0
        f0_arr = np.where(voiced_flags, raw_f0, np.nan)
        valid = raw_f0[voiced_flags]
        if valid.size > 0:
            q25, q50, q75 = np.percentile(valid, [25, 50, 75])
            pitch_stats = {
                "f0_mean_hz": _clean_float(np.mean(valid), 3),
                "f0_median_hz": _clean_float(q50, 3),
                "f0_iqr_hz": _clean_float(q75 - q25, 3),
                "f0_std_hz": _clean_float(np.std(valid), 3),
                "f0_min_hz": _clean_float(np.min(valid), 3),
                "f0_max_hz": _clean_float(np.max(valid), 3),
                "f0_range_hz": _clean_float(np.max(valid) - np.min(valid), 3),
            }
    except Exception as exc:
        print(f"  Pitch extraction failed: {exc}")

    feats = dict(praat_defaults)

    # Voice quality: jitter, true shimmer dB, APQ%, HNR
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

    # Formants F1–F3 via Burg LPC + F1/F2 articulatory dispersion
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

        if f1_vals:
            feats["f1_mean_hz"] = _clean_float(np.mean(f1_vals), 2)
            feats["f1_std_hz"] = _clean_float(np.std(f1_vals), 2)
        if f2_vals:
            feats["f2_mean_hz"] = _clean_float(np.mean(f2_vals), 2)
            feats["f2_std_hz"] = _clean_float(np.std(f2_vals), 2)
        if f3_vals:
            feats["f3_mean_hz"] = _clean_float(np.mean(f3_vals), 2)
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


def _pause_run_durations(voiced: np.ndarray, hop_duration: float) -> list[float]:
    """Return durations (seconds) of contiguous unvoiced pause segments."""
    if voiced.size == 0:
        return []
    padded = np.concatenate(([True], voiced, [True]))
    diffs = np.diff(padded.astype(int))
    starts = np.where(diffs == -1)[0]
    ends = np.where(diffs == 1)[0]
    # Keep pauses >= 80 ms so brief stop closures don't skew stats
    return [float((e - s) * hop_duration) for s, e in zip(starts, ends) if (e - s) * hop_duration >= 0.08]


def extract_energy_and_temporal(
    y: np.ndarray, sr: int
) -> tuple[dict[str, float], dict[str, float], np.ndarray]:
    hop_length = 512
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_length)[0]
    hop_duration = hop_length / sr
    total_duration = float(len(y) / sr) if sr > 0 else 0.0

    # Normalized energy entropy across frames (captures dynamic variability)
    rms_sq = np.square(rms.astype(np.float64))
    total_e = float(np.sum(rms_sq))
    if total_e > 0 and rms_sq.size > 1:
        probs = rms_sq / total_e
        probs = probs[probs > 1e-12]
        entropy = float(-np.sum(probs * np.log2(probs)) / np.log2(rms_sq.size))
    else:
        entropy = 0.0

    # Estimated SNR from active-speech (90th pct) vs noise-floor (10th pct) RMS
    if rms.size >= 4:
        p10, p90 = np.percentile(rms, [10, 90])
        snr_db = float(20.0 * np.log10(max(float(p90), 1e-6) / max(float(p10), 1e-6)))
        snr_db = max(0.0, min(80.0, snr_db))
    else:
        snr_db = 0.0

    # Clipping ratio on normalized waveform (samples near normalized peak rail)
    peak = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    if peak >= 0.94:
        clipping_ratio = float(np.mean(np.abs(y) >= peak * 0.995))
    else:
        clipping_ratio = 0.0

    energy = {
        "rms_mean": _clean_float(np.mean(rms), 6),
        "rms_std": _clean_float(np.std(rms), 6),
        "rms_max": _clean_float(np.max(rms), 6),
        "energy_entropy": _clean_float(entropy, 4),
        "estimated_snr_db": _clean_float(snr_db, 2),
        "clipping_ratio": _clean_float(clipping_ratio, 6),
    }

    threshold = float(np.mean(rms)) * 0.3
    voiced = rms > threshold
    pause_durs = _pause_run_durations(voiced, hop_duration)
    pause_count = len(pause_durs)
    voiced_duration = float(np.sum(voiced) * hop_duration)

    # Language-agnostic syllable rate estimate via smoothed RMS envelope peaks
    min_dist_frames = max(1, int(0.11 / hop_duration))  # max ~9 syllables/sec
    prom = max(float(np.std(rms)) * 0.35, 1e-4)
    peaks, _ = find_peaks(rms, distance=min_dist_frames, prominence=prom, height=threshold)
    syllable_rate = float(len(peaks) / total_duration) if total_duration > 0 else 0.0
    articulation_rate = float(len(peaks) / voiced_duration) if voiced_duration > 0.25 else 0.0

    temporal = {
        "pause_count": pause_count,
        "avg_pause_duration_sec": _clean_float(np.mean(pause_durs), 3) if pause_durs else 0.0,
        "max_pause_duration_sec": _clean_float(np.max(pause_durs), 3) if pause_durs else 0.0,
        "voiced_duration_sec": _clean_float(voiced_duration, 3),
        "total_duration_sec": _clean_float(total_duration, 3),
        "voiced_fraction": _clean_float(voiced_duration / total_duration, 4) if total_duration > 0 else 0.0,
        "speech_rate_approx": _clean_float(pause_count / total_duration, 4) if total_duration > 0 else 0.0,
        "syllable_rate_hz": _clean_float(syllable_rate, 3),
        "articulation_rate_hz": _clean_float(articulation_rate, 3),
    }
    return energy, temporal, rms


def assess_recording_quality(features: dict) -> dict:
    """Assess signal suitability before interpreting sensitive perturbation metrics."""
    snr = float(features.get("estimated_snr_db", 0.0) or 0.0)
    clip = float(features.get("clipping_ratio", 0.0) or 0.0)
    duration = float(features.get("total_duration_sec", 0.0) or 0.0)
    voiced = float(features.get("voiced_fraction", 0.0) or 0.0)

    score = 100
    issues: list[str] = []

    if duration < 1.5:
        score -= 35
        issues.append(f"Very short clip ({duration:.1f}s). Aim for 3–15s of steady speech.")
    elif duration < 2.5:
        score -= 15
        issues.append(f"Short clip ({duration:.1f}s). Longer utterances stabilize jitter/shimmer.")

    if voiced < 0.15:
        score -= 45
        issues.append("Very little voiced speech detected; check microphone level or background silence.")
    elif voiced < 0.35:
        score -= 15
        issues.append("High share of silence or unvoiced frames relative to speech.")

    if snr < 10.0:
        score -= 30
        issues.append(f"Low signal-to-noise ratio ({snr:.1f} dB). Background noise can inflate jitter/shimmer.")
    elif snr < 16.0:
        score -= 12
        issues.append(f"Moderate background noise ({snr:.1f} dB SNR).")

    if clip > 0.01:
        score -= 25
        issues.append(f"Possible audio clipping detected ({clip * 100:.2f}% peak samples). Lower mic gain.")
    elif clip > 0.002:
        score -= 10
        issues.append("Minor peak saturation detected; avoid speaking directly into the mic.")

    score = max(0, min(100, int(score)))
    grade = "good" if score >= 75 else ("fair" if score >= 45 else "poor")

    return {
        "grade": grade,
        "score": score,
        "snr_db": round(snr, 1),
        "clipping_pct": round(clip * 100, 3),
        "duration_sec": round(duration, 2),
        "voiced_pct": round(voiced * 100, 1),
        "issues": issues,
    }


def build_contours(
    y: np.ndarray,
    sr: int,
    f0: np.ndarray,
    voiced_flag: np.ndarray,
    rms: np.ndarray,
    n_points: int = 120,
    n_wave: int = 160,
) -> dict:
    duration = float(len(y) / sr) if sr > 0 else 0.0
    times_out = np.linspace(0.0, duration, n_points)

    n_frames = len(f0)
    f0_sampled: list[float | None] = []
    if n_frames > 0:
        f0_clean = np.where(voiced_flag & ~np.isnan(f0), f0, np.nan)
        for i in range(n_points):
            lo = int(i * n_frames / n_points)
            hi = max(lo + 1, int((i + 1) * n_frames / n_points))
            valid = f0_clean[lo:hi][~np.isnan(f0_clean[lo:hi])]
            f0_sampled.append(_clean_float(np.median(valid), 1) if len(valid) > 0 else None)
    else:
        f0_sampled = [None] * n_points

    peak_rms = float(np.max(rms)) if len(rms) else 0.0
    eps = 1e-6
    rms_db = np.clip(20.0 * np.log10(np.maximum(rms, eps) / max(peak_rms, eps)), -60.0, 0.0)
    n_rms = len(rms_db)
    energy_sampled = [
        _clean_float(
            np.mean(rms_db[int(i * n_rms / n_points) : max(int(i * n_rms / n_points) + 1, int((i + 1) * n_rms / n_points))]),
            1,
        )
        for i in range(n_points)
    ]

    n_samples = len(y)
    waveform = (
        [
            _clean_float(np.max(np.abs(y[int(i * n_samples / n_wave) : max(int(i * n_samples / n_wave) + 1, int((i + 1) * n_samples / n_wave))])), 3)
            for i in range(n_wave)
        ]
        if n_samples > 0
        else [0.0] * n_wave
    )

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
            "recording_quality": assess_recording_quality(features),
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
