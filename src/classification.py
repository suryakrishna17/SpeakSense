"""Speech classification using pure scikit-learn soft-voting ensembles.

Production stack (Render Free 512 MB RAM safe — zero extra dependencies):
  - RandomForestClassifier
  - HistGradientBoostingClassifier
  - SVC (RBF kernel, calibrated probabilities)

Three real-data screening tasks:
  - age_classification: adult vs child
  - gender_classification: male vs female
  - typicality_classification: typical vs atypical (clinical dysarthria screening)

When trained `.pkl` artifacts are absent from `models/`, SpeakSense transparently
falls back to deterministic clinical acoustic threshold heuristics.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

# v3 86-feature subsets per task (language-agnostic vocal tract physics)
AGE_FEATURES = [
    "f0_mean_hz", "f0_median_hz", "f0_iqr_hz", "f0_std_hz", "f0_min_hz", "f0_max_hz",
    "f1_mean_hz", "f2_mean_hz", "f3_mean_hz", "f1_std_hz", "f2_std_hz",
    "spectral_centroid_mean", "spectral_centroid_std", "spectral_bandwidth_mean", "spectral_rolloff_mean",
    *[f"mfcc_{i}_mean" for i in range(1, 14)],
    *[f"mfcc_{i}_std" for i in range(1, 14)],
]

GENDER_FEATURES = [
    "f0_mean_hz", "f0_median_hz", "f0_iqr_hz", "f0_std_hz", "f0_min_hz", "f0_max_hz", "f0_range_hz",
    "f1_mean_hz", "f2_mean_hz", "f3_mean_hz",
    "spectral_centroid_mean", "spectral_bandwidth_mean", "zcr_mean",
    *[f"mfcc_{i}_mean" for i in range(1, 14)],
]

# Speaker-disjoint ablation on TORGO (15 speakers) showed raw MFCCs/spectral features
# overfit speaker/mic identity (AUC 0.497), whereas universal timing & voicing features
# generalize cleanly across unseen speakers and languages (AUC ~0.63).
ATYPICAL_FEATURES = [
    "voiced_fraction",
    "avg_pause_duration_sec",
    "max_pause_duration_sec",
    "pause_count",
    "speech_rate_approx",
]

# Prosody, energy, perturbation & spectral shape drive speaker-independent affective tone
EMOTION_FEATURES = [
    "f0_mean_hz", "f0_median_hz", "f0_iqr_hz", "f0_std_hz", "f0_range_hz", "f0_max_hz",
    "rms_mean", "rms_std", "energy_entropy",
    "spectral_centroid_mean", "spectral_centroid_std", "spectral_bandwidth_mean", "spectral_rolloff_mean",
    "zcr_mean", "syllable_rate_hz", "voiced_fraction",
    "jitter_local_pct", "shimmer_local_db", "hnr_mean_db",
    *[f"mfcc_{i}_mean" for i in range(1, 14)],
    *[f"mfcc_{i}_std" for i in range(1, 14)],
]

# Pure dysphonia & vocal timing features (excludes MFCC/spectral to reduce room/mic bias).
# Note: Italian PD corpus still shows cohort HNR/shimmer inversion — strictly RESEARCH ONLY.
PARKINSONS_FEATURES = [
    "f0_std_hz", "f0_iqr_hz", "f0_range_hz",
    "jitter_local_pct", "jitter_rap_pct", "jitter_ppq5_pct",
    "shimmer_local_db", "shimmer_apq3_pct", "shimmer_apq5_pct",
    "hnr_mean_db",
    "voiced_fraction", "pause_count", "avg_pause_duration_sec", "speech_rate_approx", "syllable_rate_hz",
]

JITTER_LOCAL_CUTOFF_PCT = 1.04
SHIMMER_LOCAL_CUTOFF_DB = 0.35
HNR_MIN_CUTOFF_DB = 15.0

_MODEL_CACHE: dict[str, dict] = {}


def build_ensemble(random_state: int = 42) -> Pipeline:
    """Build a compact, Render-safe pure scikit-learn soft-voting ensemble."""
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_split=4,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1,
    )
    hgb = HistGradientBoostingClassifier(
        max_iter=120,
        max_depth=6,
        learning_rate=0.06,
        l2_regularization=1.0,
        random_state=random_state,
    )
    svm = SVC(
        kernel="rbf",
        C=2.0,
        gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=random_state,
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("ensemble", VotingClassifier(
            estimators=[("rf", rf), ("hgb", hgb), ("svm", svm)],
            voting="soft",
        )),
    ])


def _pin_single_threaded(pipeline) -> None:
    """Prevent pickled estimators (e.g. RF saved with n_jobs=-1) from spawning host-core threads."""
    try:
        voting = pipeline.named_steps.get("ensemble")
        if voting is not None:
            if hasattr(voting, "n_jobs"):
                voting.n_jobs = 1
            for est in getattr(voting, "estimators_", []):
                if hasattr(est, "n_jobs"):
                    est.n_jobs = 1
            for _, est in getattr(voting, "estimators", []):
                if hasattr(est, "n_jobs"):
                    est.n_jobs = 1
    except Exception:
        pass


def load_model_bundle(task_name: str, model_path: str | Path | None = None) -> dict | None:
    path = Path(model_path) if model_path else MODELS_DIR / f"{task_name}_model.pkl"
    if not path.exists():
        return None
    key = str(path.resolve())
    if key not in _MODEL_CACHE:
        bundle = joblib.load(path)
        _pin_single_threaded(bundle.get("model"))
        _MODEL_CACHE[key] = bundle
    return _MODEL_CACHE[key]


def load_model_metrics() -> dict | None:
    if not METRICS_PATH.exists():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def train_classifier(
    features_df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str,
    task_name: str,
    cv_folds: int = 5,
    group_col: str | None = "speaker_group",
    dataset_note: str = "",
) -> dict:
    """Train and rigorously evaluate using speaker-disjoint StratifiedGroupKFold."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    valid = features_df[label_col].notna() & features_df[label_col].ne("unknown")
    df = features_df[valid].copy().reset_index(drop=True)
    available_cols = [c for c in feature_cols if c in df.columns]

    X = df[available_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
    y = df[label_col].astype(str).values
    classes, counts = np.unique(y, return_counts=True)

    if len(classes) < 2 or int(np.min(counts)) < 2:
        return {
            "task": task_name,
            "skipped": True,
            "reason": "Need at least 2 classes with >=2 samples each for supervised training",
            "classes": classes.tolist(),
        }

    # Determine unique speakers per class for honest speaker-disjoint CV
    unique_groups = df[group_col].nunique() if group_col and group_col in df.columns else 0
    spk_per_class = (
        [int(df.loc[df[label_col] == cls, group_col].nunique()) for cls in classes]
        if group_col and group_col in df.columns
        else [0]
    )
    if group_col and group_col in df.columns and unique_groups >= 4 and min(spk_per_class) >= 2:
        groups = df[group_col].astype(str).values
        n_splits = max(2, min(cv_folds, int(min(spk_per_class))))
        cv = StratifiedGroupKFold(n_splits=n_splits)
        cv_strategy = f"StratifiedGroupKFold ({n_splits}-fold speaker-disjoint)"
        oof_proba = cross_val_predict(
            build_ensemble(), X, y, cv=cv, groups=groups, method="predict_proba"
        )
    else:
        n_splits = max(2, min(cv_folds, int(np.min(counts))))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_strategy = f"StratifiedKFold ({n_splits}-fold)"
        oof_proba = cross_val_predict(build_ensemble(), X, y, cv=cv, method="predict_proba")

    oof_idx = np.argmax(oof_proba, axis=1)
    model_classes = sorted(classes.tolist())
    oof_pred = np.array([model_classes[i] for i in oof_idx])

    acc = float(np.mean(oof_pred == y))
    bal_acc = float(balanced_accuracy_score(y, oof_pred))
    f1_w = float(f1_score(y, oof_pred, average="weighted"))
    f1_m = float(f1_score(y, oof_pred, average="macro"))
    roc_auc = None
    if len(model_classes) == 2:
        try:
            y_bin = (y == model_classes[1]).astype(int)
            roc_auc = round(float(roc_auc_score(y_bin, oof_proba[:, 1])), 4)
        except Exception:
            roc_auc = None

    cm = confusion_matrix(y, oof_pred, labels=model_classes).tolist()

    # Fit final production model on all valid samples
    final_model = build_ensemble()
    final_model.fit(X, y)

    model_path = MODELS_DIR / f"{task_name}_model.pkl"
    bundle = {
        "model": final_model,
        "feature_cols": available_cols,
        "classes": final_model.classes_.tolist(),
        "cv_strategy": cv_strategy,
        "metrics": {
            "samples": int(len(y)),
            "unique_speakers": int(unique_groups) if unique_groups else None,
            "class_counts": {c: int(n) for c, n in zip(classes.tolist(), counts.tolist())},
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "f1_weighted": round(f1_w, 4),
            "f1_macro": round(f1_m, 4),
            "roc_auc": roc_auc,
            "confusion_matrix": cm,
            "labels": model_classes,
            "dataset": dataset_note,
        },
    }
    joblib.dump(bundle, model_path, compress=3)
    _MODEL_CACHE[str(model_path.resolve())] = bundle

    return {
        "task": task_name,
        "model_path": str(model_path),
        "model_size_kb": round(model_path.stat().st_size / 1024, 1),
        "cv_strategy": cv_strategy,
        "architecture": "RandomForest + HistGradientBoosting + RBF-SVM (soft voting)",
        **bundle["metrics"],
    }


def predict_single(features: dict, task_name: str, model_path: str | Path | None = None) -> dict:
    saved = load_model_bundle(task_name, model_path=model_path)
    if saved is None:
        return {"prediction": "unknown", "confidence": 0.0, "probabilities": {}, "error": "Model not trained"}

    model = saved["model"]
    feature_cols = saved["feature_cols"]
    classes = saved.get("classes", [])

    row = []
    for c in feature_cols:
        val = float(features.get(c, 0.0) or 0.0)
        row.append(0.0 if not np.isfinite(val) else val)

    X = np.array([row], dtype=np.float64)
    proba = model.predict_proba(X)[0]
    pred_idx = int(np.argmax(proba))
    prediction = classes[pred_idx] if classes else str(pred_idx)

    return {
        "prediction": prediction,
        "confidence": round(float(proba[pred_idx]), 4),
        "probabilities": {cls: round(float(p), 4) for cls, p in zip(classes, proba)},
        "source": "ensemble_ml",
    }


def heuristic_classification(features: dict) -> dict:
    """Transparent clinical threshold fallback when trained models are absent."""
    f0 = float(features.get("f0_median_hz") or features.get("f0_mean_hz") or 0.0)
    f1 = float(features.get("f1_mean_hz", 0.0) or 0.0)
    f2 = float(features.get("f2_mean_hz", 0.0) or 0.0)
    jitter = float(features.get("jitter_local_pct", 0.0) or 0.0)
    shimmer = float(features.get("shimmer_local_db", 0.0) or 0.0)
    hnr = float(features.get("hnr_mean_db", 0.0) or 0.0)
    voiced = float(features.get("voiced_fraction", 0.0) or 0.0)
    pauses = int(features.get("pause_count", 0) or 0)
    duration = float(features.get("total_duration_sec", 0.0) or 0.0)

    if f0 <= 0.0 or (duration > 0 and voiced < 0.05):
        unknown_entry = {
            "prediction": "unknown",
            "confidence": 0.0,
            "probabilities": {},
            "source": "clinical_heuristic",
            "reason": "Insufficient voiced speech detected to classify reliably.",
        }
        return {"age": dict(unknown_entry), "gender": dict(unknown_entry), "typicality": dict(unknown_entry)}

    age_score = 0
    if f0 >= 240:
        age_score += 2
    elif f0 >= 215:
        age_score += 1
    if f1 >= 650:
        age_score += 1
    if f2 >= 1700:
        age_score += 1
    age_pred = "child" if age_score >= 2 else "adult"
    age_conf = round(min(0.90, 0.58 + (age_score if age_pred == "child" else (4 - age_score)) * 0.07), 4)

    if age_pred == "child":
        gender_pred, gender_conf, gender_probs = "unknown", 0.0, {}
    elif f0 >= 165:
        gender_pred = "female"
        gender_conf = 0.78 if f0 >= 190 else 0.64
        gender_probs = {"female": gender_conf, "male": round(1 - gender_conf, 4)}
    else:
        gender_pred = "male"
        gender_conf = 0.78 if f0 <= 145 else 0.64
        gender_probs = {"male": gender_conf, "female": round(1 - gender_conf, 4)}

    pause_rate = (pauses / duration) if duration > 0 else 0.0
    flags = [
        jitter > JITTER_LOCAL_CUTOFF_PCT,
        shimmer > SHIMMER_LOCAL_CUTOFF_DB,
        0 < hnr < HNR_MIN_CUTOFF_DB,
        0 < voiced < 0.45,
        pause_rate >= 1.2 and pauses >= 10,
    ]
    score = sum(flags)
    typ_pred = "atypical" if score > 0 else "typical"
    typ_conf = round(min(0.92, 0.64 + score * 0.07), 4)

    return {
        "age": {
            "prediction": age_pred,
            "confidence": age_conf,
            "probabilities": {
                "adult": round(1 - age_conf, 4) if age_pred == "child" else age_conf,
                "child": age_conf if age_pred == "child" else round(1 - age_conf, 4),
            },
            "source": "clinical_heuristic",
        },
        "gender": {
            "prediction": gender_pred,
            "confidence": gender_conf,
            "probabilities": gender_probs,
            "source": "clinical_heuristic",
        },
        "typicality": {
            "prediction": typ_pred,
            "confidence": typ_conf,
            "probabilities": {
                "atypical": typ_conf if typ_pred == "atypical" else round(1 - typ_conf, 4),
                "typical": round(1 - typ_conf, 4) if typ_pred == "atypical" else typ_conf,
            },
            "source": "clinical_heuristic",
        },
    }


def classify_speaker(features: dict) -> dict:
    """Run trained pure-sklearn ML ensembles when available; fall back cleanly per task."""
    fallback = heuristic_classification(features)

    # Guard completely silent / unvoiced clips regardless of model weights
    f0 = float(features.get("f0_median_hz") or features.get("f0_mean_hz") or 0.0)
    voiced = float(features.get("voiced_fraction", 0.0) or 0.0)
    duration = float(features.get("total_duration_sec", 0.0) or 0.0)
    if f0 <= 0.0 or (duration > 0 and voiced < 0.05):
        return {
            **fallback,
            "mode": "clinical_heuristic",
            "summary": "UNKNOWN | UNKNOWN | UNKNOWN",
        }

    age_res = predict_single(features, "age_classification")
    gender_res = predict_single(features, "gender_classification")
    typ_res = predict_single(features, "typicality_classification")

    used_ml = any(r.get("source") == "ensemble_ml" for r in (age_res, gender_res, typ_res))

    if age_res.get("source") != "ensemble_ml":
        age_res = fallback["age"]
    if gender_res.get("source") != "ensemble_ml":
        gender_res = fallback["gender"]
    if typ_res.get("source") != "ensemble_ml":
        typ_res = fallback["typicality"]

    # Record perturbation threshold breaches transparently without clobbering real ML predictions
    jitter = float(features.get("jitter_local_pct", 0.0) or 0.0)
    shimmer = float(features.get("shimmer_local_db", 0.0) or 0.0)
    hnr = float(features.get("hnr_mean_db", 0.0) or 0.0)
    rule_atypical = (
        jitter > JITTER_LOCAL_CUTOFF_PCT
        or shimmer > SHIMMER_LOCAL_CUTOFF_DB
        or (0 < hnr < HNR_MIN_CUTOFF_DB)
    )
    if rule_atypical and typ_res.get("source") == "clinical_heuristic" and typ_res.get("prediction") == "typical":
        typ_res = {
            **typ_res,
            "prediction": "atypical",
            "rule_override": True,
            "reason": f"Jitter={jitter:.2f}%, Shimmer={shimmer:.2f} dB, HNR={hnr:.1f} dB",
        }
    elif rule_atypical and typ_res.get("source") == "ensemble_ml":
        typ_res = {
            **typ_res,
            "perturbation_flag": True,
            "perturbation_note": f"Threshold check noted Jitter={jitter:.2f}%, Shimmer={shimmer:.2f} dB, HNR={hnr:.1f} dB",
        }

    return {
        "age": age_res,
        "gender": gender_res,
        "typicality": typ_res,
        "mode": "ensemble_ml" if used_ml else "clinical_heuristic",
        "summary": (
            f"{age_res['prediction'].upper()} | "
            f"{gender_res['prediction'].upper()} | "
            f"{typ_res['prediction'].upper()}"
        ),
    }


def run_extended_models(features: dict) -> dict:
    """Run optional trained affective prosody & Parkinson's research screening models."""
    f0 = float(features.get("f0_median_hz") or features.get("f0_mean_hz") or 0.0)
    voiced = float(features.get("voiced_fraction", 0.0) or 0.0)
    duration = float(features.get("total_duration_sec", 0.0) or 0.0)
    enough_speech = f0 > 0.0 and not (duration > 0 and voiced < 0.05)

    emotion_out: dict = {"available": False}
    if enough_speech:
        res = predict_single(features, "emotion_classification")
        if res.get("source") == "ensemble_ml":
            emotion_out = {
                "available": True,
                **res,
                "note": "Affective prosody estimate from 4-class RAVDESS ensemble (tone/energy, not mental health assessment).",
            }

    pd_out: dict = {"available": False}
    if enough_speech:
        res = predict_single(features, "parkinsons_research")
        if res.get("source") == "ensemble_ml":
            pd_out = {
                "available": True,
                "research_only": True,
                **res,
                "note": (
                    "RESEARCH ONLY — trained on Italian Parkinson's Voice & Speech (age-matched Elderly HC vs PD). "
                    "Audit warning: corpus sessions show inverted HNR/shimmer between HC & PD; do NOT interpret as medical risk."
                ),
            }

    return {
        "emotion": emotion_out,
        "parkinsons_research": pd_out,
    }


def train_all(features_df: pd.DataFrame) -> list[dict]:
    """Train all tasks that have real ground-truth labels in features_df."""
    results = []
    if "age_label" in features_df.columns:
        results.append(train_classifier(features_df, AGE_FEATURES, "age_label", "age_classification"))
    if "gender_label" in features_df.columns:
        results.append(train_classifier(features_df, GENDER_FEATURES, "gender_label", "gender_classification"))
    if "typicality_label" in features_df.columns:
        results.append(train_classifier(features_df, ATYPICAL_FEATURES, "typicality_label", "typicality_classification"))
    return results
