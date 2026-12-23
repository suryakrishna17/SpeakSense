"""Explainability, composite voice index, and clinical threshold comparison."""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np

try:
    import shap
except ImportError:
    shap = None

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"

CLINICAL_RANGES: dict[str, dict] = {
    "jitter_local_pct": {
        "normal": (0.0, 1.04),
        "display_max": 3.0,
        "unit": "%",
        "label": "Jitter (Local)",
        "note": "Cycle-to-cycle pitch period variation",
    },
    "shimmer_local_db": {
        "normal": (0.0, 0.35),
        "display_max": 1.2,
        "unit": "dB",
        "label": "Shimmer (Local)",
        "note": "Cycle-to-cycle vocal amplitude variation (true Praat dB)",
    },
    "hnr_mean_db": {
        "normal": (20.0, 40.0),
        "display_max": 40.0,
        "unit": "dB",
        "label": "Harmonics-to-Noise Ratio",
        "inverted": True,
        "note": "Higher values indicate clearer, less breathy phonation",
    },
    "f0_median_hz": {
        "normal": (85.0, 255.0),
        "display_max": 450.0,
        "unit": "Hz",
        "label": "Median Pitch (F0)",
        "note": "Adult normative band (children typically 250–400 Hz)",
    },
    "voiced_fraction": {
        "normal": (0.50, 1.0),
        "display_max": 1.0,
        "unit": "",
        "label": "Voiced Speech Fraction",
        "inverted": True,
        "note": "Share of total duration with active speech energy",
    },
    "syllable_rate_hz": {
        "normal": (2.5, 6.0),
        "display_max": 9.0,
        "unit": "syl/s",
        "label": "Acoustic Syllable Rate",
        "note": "Language-agnostic envelope peak rate estimate",
    },
    "f1_mean_hz": {
        "normal": (300.0, 900.0),
        "display_max": 1200.0,
        "unit": "Hz",
        "label": "Formant F1",
        "note": "Correlates with jaw opening & vocal tract length",
    },
    "f2_mean_hz": {
        "normal": (900.0, 2400.0),
        "display_max": 3000.0,
        "unit": "Hz",
        "label": "Formant F2",
        "note": "Correlates with tongue position & resonance",
    },
}

FEATURE_LABELS: dict[str, str] = {
    "f0_mean_hz": "Average pitch (F0)",
    "f0_median_hz": "Median pitch (F0)",
    "f0_iqr_hz": "Pitch IQR spread",
    "f0_std_hz": "Pitch variability",
    "f0_min_hz": "Minimum pitch",
    "f0_max_hz": "Maximum pitch",
    "f0_range_hz": "Pitch range",
    "jitter_local_pct": "Pitch perturbation (jitter)",
    "jitter_rap_pct": "Relative avg. perturbation",
    "jitter_ppq5_pct": "5-pt pitch perturbation",
    "shimmer_local_db": "Amplitude perturbation (shimmer)",
    "shimmer_apq3_pct": "3-pt amplitude perturbation",
    "shimmer_apq5_pct": "5-pt amplitude perturbation",
    "hnr_mean_db": "Voice clarity (HNR)",
    "voiced_fraction": "Voiced speech ratio",
    "pause_count": "Pause count",
    "avg_pause_duration_sec": "Avg. pause duration",
    "syllable_rate_hz": "Syllable rate (est.)",
    "articulation_rate_hz": "Articulation rate (est.)",
    "speech_rate_approx": "Pause rate (pauses/s)",
    "spectral_centroid_mean": "Spectral brightness",
    "f1_mean_hz": "First formant (F1)",
    "f2_mean_hz": "Second formant (F2)",
    "f3_mean_hz": "Third formant (F3)",
    "f1_std_hz": "F1 dispersion",
    "f2_std_hz": "F2 dispersion",
    "rms_mean": "Average loudness (RMS)",
    "rms_std": "Loudness variability",
    "energy_entropy": "Energy entropy",
    "estimated_snr_db": "Estimated SNR",
    "zcr_mean": "Zero-crossing rate",
}


def _clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, float(v)))


def compute_voice_quality_index(features: dict) -> dict:
    """Compute a transparent 0–100 non-calibrated acoustic composite index.

    This is an interpretable screening summary combining vocal stability,
    harmonic clarity, voicing fluency, articulatory resonance, and signal projection.
    """
    jitter = float(features.get("jitter_local_pct", 0.0) or 0.0)
    shimmer = float(features.get("shimmer_local_db", 0.0) or 0.0)
    hnr = float(features.get("hnr_mean_db", 0.0) or 0.0)
    voiced = float(features.get("voiced_fraction", 0.0) or 0.0)
    f0_iqr = float(features.get("f0_iqr_hz", features.get("f0_std_hz", 0.0)) or 0.0)
    f0_med = float(features.get("f0_median_hz", features.get("f0_mean_hz", 0.0)) or 0.0)
    f2_std = float(features.get("f2_std_hz", 0.0) or 0.0)
    syl = float(features.get("syllable_rate_hz", 0.0) or 0.0)
    snr = float(features.get("estimated_snr_db", 0.0) or 0.0)

    if f0_med <= 0.0:
        return {
            "overall": 0,
            "band": "unscored",
            "subscores": {
                "stability": 0,
                "clarity": 0,
                "fluency": 0,
                "resonance": 0,
                "projection": 0,
            },
        }

    jitter_score = _clamp(100.0 - (jitter / 2.6) * 100.0)
    shimmer_score = _clamp(100.0 - (shimmer / 1.1) * 100.0)
    stability = round(0.5 * jitter_score + 0.5 * shimmer_score)

    clarity = round(_clamp((hnr / 26.0) * 100.0))

    syl_score = 100.0 if 2.5 <= syl <= 6.0 else _clamp(100.0 - min(abs(syl - 2.5), abs(syl - 6.0)) * 22.0)
    fluency = round(0.55 * _clamp(voiced * 115.0) + 0.45 * syl_score)

    resonance = round(_clamp(0.6 * min(100.0, (f2_std / 520.0) * 100.0) + 0.4 * _clamp(100.0 - max(0.0, f0_iqr - 90.0))))
    projection = round(_clamp((snr / 32.0) * 100.0))

    overall = round(
        0.30 * stability
        + 0.25 * clarity
        + 0.20 * fluency
        + 0.15 * resonance
        + 0.10 * projection
    )
    band = "strong" if overall >= 75 else ("moderate" if overall >= 52 else "review")

    return {
        "overall": int(_clamp(overall)),
        "band": band,
        "subscores": {
            "stability": int(stability),
            "clarity": int(clarity),
            "fluency": int(fluency),
            "resonance": int(resonance),
            "projection": int(projection),
        },
        "note": "Composite acoustic screening index (non-calibrated; for comparative tracking and triage only).",
    }


def _load_model(task_name: str) -> dict | None:
    path = MODELS_DIR / f"{task_name}_model.pkl"
    if not path.exists():
        return None
    return joblib.load(path)


def _top_features(values: dict[str, float], n: int = 10) -> list[dict]:
    ranked = sorted(values.items(), key=lambda kv: abs(kv[1]), reverse=True)[:n]
    return [
        {
            "feature": k,
            "label": FEATURE_LABELS.get(k, k.replace("_", " ")),
            "shap_value": round(float(v), 5),
            "direction": "increases" if v >= 0 else "decreases",
        }
        for k, v in ranked
    ]


def compute_shap_values(features: dict, task_name: str) -> dict:
    bundle = _load_model(task_name)
    if bundle is None:
        return {"available": False, "error": f"Model {task_name} not trained yet"}

    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    classes = bundle.get("classes", [])

    X = np.array([[float(features.get(c, 0.0) or 0.0) for c in feature_cols]])
    proba = model.predict_proba(X)[0]
    pred_idx = int(np.argmax(proba))
    prediction = classes[pred_idx] if classes else str(pred_idx)
    confidence = float(proba[pred_idx])

    rf = model.named_steps["ensemble"].estimators_[0][1]
    scaler = model.named_steps["scaler"]
    X_scaled = scaler.transform(X)

    if shap is not None:
        try:
            explainer = shap.TreeExplainer(rf)
            shap_vals = explainer.shap_values(X_scaled)
            if isinstance(shap_vals, list):
                sv = shap_vals[pred_idx][0]
            elif getattr(shap_vals, "ndim", 0) == 3:
                sv = shap_vals[0, :, pred_idx]
            else:
                sv = shap_vals[0]

            shap_dict = {col: float(sv[i]) for i, col in enumerate(feature_cols)}
            exp_val = explainer.expected_value
            base_value = float(exp_val[pred_idx] if isinstance(exp_val, (np.ndarray, list)) else exp_val)
            return {
                "available": True,
                "method": "shap",
                "task": task_name,
                "prediction": prediction,
                "confidence": round(confidence, 4),
                "base_value": round(base_value, 4),
                "top_features": _top_features(shap_dict, n=10),
            }
        except Exception:
            pass

    try:
        imp_dict = {col: float(rf.feature_importances_[i]) for i, col in enumerate(feature_cols)}
        return {
            "available": True,
            "method": "rf_importance",
            "task": task_name,
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "base_value": 0.5,
            "top_features": _top_features(imp_dict, n=10),
            "note": "Showing Random Forest feature importance (SHAP unavailable).",
        }
    except Exception as exc:
        return {"available": False, "error": str(exc), "prediction": prediction, "confidence": confidence}


def generate_clinical_explanation(
    features: dict,
    classification: dict,
    recording_quality: dict | None = None,
) -> dict:
    age = classification.get("age", {}).get("prediction", "unknown")
    gender = classification.get("gender", {}).get("prediction", "unknown")
    typicality = classification.get("typicality", {}).get("prediction", "unknown")

    flags: list[str] = []
    clinical_checks: list[dict] = []

    for key, ref in CLINICAL_RANGES.items():
        raw_val = features.get(key)
        if raw_val is None:
            continue
        val = float(raw_val)
        lo, hi = ref["normal"]
        unit = ref["unit"]
        inv = ref.get("inverted", False)

        status = "normal"
        if val == 0.0 and key in ("f0_median_hz", "hnr_mean_db", "f1_mean_hz", "f2_mean_hz", "syllable_rate_hz"):
            status = "unmeasured"
        elif inv:
            if val < lo:
                status = "below_normal"
        else:
            if val < lo:
                status = "below_normal"
            elif val > hi:
                status = "above_normal"

        clinical_checks.append({
            "key": key,
            "parameter": ref["label"],
            "value": round(val, 4),
            "unit": unit,
            "normal_min": lo,
            "normal_max": hi,
            "display_max": ref["display_max"],
            "normal_range": f"{lo}–{hi} {unit}".strip(),
            "status": status,
            "flag": status in ("above_normal", "below_normal"),
            "note": ref["note"],
        })

        if status in ("above_normal", "below_normal"):
            direction = "elevated" if status == "above_normal" else "reduced"
            flags.append(f"{ref['label']} is {direction} ({val:.2f}{(' ' + unit) if unit else ''}, ref {lo}–{hi})")

    parts: list[str] = []
    if age == "unknown":
        parts.append(
            "Insufficient voiced speech was detected to estimate speaker demographics or voice quality reliably. "
            "Try a clearer recording with at least 2–3 seconds of sustained speech."
        )
    elif age == "child":
        parts.append(
            "Acoustic markers point toward a child speaker profile, with elevated median fundamental frequency "
            "and higher formant resonances consistent with a shorter vocal tract."
        )
    else:
        gender_phrase = f" ({gender} pitch profile)" if gender in ("male", "female") else ""
        parts.append(
            f"Acoustic profile is consistent with an adult speaker{gender_phrase}. "
            "All vocal-tract and perturbation features are language-agnostic."
        )

    if typicality == "atypical":
        if flags:
            parts.append(
                f"Voice quality screening flagged {len(flags)} parameter(s): {'; '.join(flags[:3])}. "
                "These perturbations may warrant follow-up review by a speech-language pathologist."
            )
        else:
            parts.append(
                "Combined acoustic markers triggered an atypical speech screening flag. "
                "Consider follow-up review with a qualified speech-language pathologist."
            )
    elif typicality == "typical":
        parts.append(
            "Jitter, true decibel shimmer, and harmonics-to-noise ratio all remain within typical clinical "
            "screening limits."
        )

    if recording_quality and recording_quality.get("grade") == "poor":
        parts.append(
            "Note: Signal quality was rated POOR (noise, clipping, or short duration), which can inflate "
            "perturbation values — consider re-recording in a quieter environment."
        )

    return {
        "summary": f"{age.upper()} | {gender.upper()} | {typicality.upper()}",
        "narrative": " ".join(parts),
        "clinical_checks": clinical_checks,
        "flags": flags,
        "flag_count": len(flags),
        "disclaimer": (
            "SpeakSense is an AI-assisted acoustic screening tool, not a clinical diagnostic device. "
            "All results should be reviewed by a qualified speech-language pathologist."
        ),
    }


def explain_all(
    features: dict,
    classification: dict,
    recording_quality: dict | None = None,
) -> dict:
    return {
        "age_explanation": compute_shap_values(features, "age_classification"),
        "gender_explanation": compute_shap_values(features, "gender_classification"),
        "typicality_explanation": compute_shap_values(features, "typicality_classification"),
        "clinical": generate_clinical_explanation(features, classification, recording_quality=recording_quality),
    }
