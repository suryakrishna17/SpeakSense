"""Speech classification using RF + XGBoost + SVM soft-voting ensembles.

Three clinical screening tasks:
  - age_classification: adult vs child
  - gender_classification: male vs female
  - typicality_classification: typical vs atypical

When trained model artifacts are absent from `models/`, SpeakSense transparently
falls back to deterministic clinical threshold heuristics and marks every
prediction with `source: "clinical_heuristic"`.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"

AGE_FEATURES = [
    "f0_mean_hz", "f0_std_hz", "f0_min_hz", "f0_max_hz",
    "f1_mean_hz", "f2_mean_hz", "f3_mean_hz",
    "spectral_centroid_mean", "spectral_centroid_std", "spectral_bandwidth_mean",
    *[f"mfcc_{i}_mean" for i in range(1, 14)],
    *[f"mfcc_{i}_std" for i in range(1, 14)],
]

GENDER_FEATURES = [
    "f0_mean_hz", "f0_std_hz", "f0_min_hz", "f0_max_hz", "f0_range_hz",
    "f1_mean_hz", "f2_mean_hz", "spectral_centroid_mean", "zcr_mean",
    *[f"mfcc_{i}_mean" for i in range(1, 14)],
]

ATYPICAL_FEATURES = [
    "jitter_local_pct", "jitter_rap_pct", "jitter_ppq5_pct",
    "shimmer_local_db", "shimmer_apq3_pct", "shimmer_apq5_pct",
    "hnr_mean_db",
    "voiced_fraction", "pause_count", "speech_rate_approx",
    "f0_std_hz", "f0_range_hz", "rms_std",
    *[f"mfcc_{i}_mean" for i in range(1, 8)],
]

# Clinical screening thresholds from voice pathology literature
JITTER_LOCAL_CUTOFF_PCT = 1.04
SHIMMER_LOCAL_CUTOFF_DB = 0.35
HNR_MIN_CUTOFF_DB = 15.0


def build_ensemble(random_state: int = 42) -> Pipeline:
    from xgboost import XGBClassifier

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        random_state=random_state,
        n_jobs=-1,
    )
    xgb = XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=random_state,
    )
    svm = SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=random_state)

    return Pipeline([
        ("scaler", StandardScaler()),
        ("ensemble", VotingClassifier(
            estimators=[("rf", rf), ("xgb", xgb), ("svm", svm)],
            voting="soft",
        )),
    ])


def train_classifier(
    features_df: pd.DataFrame,
    feature_cols: list[str],
    label_col: str,
    task_name: str,
    cv_folds: int = 5,
    group_col: str | None = "speaker_group",
) -> dict:
    """Train and cross-validate a task ensemble with optional speaker-group CV."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    valid = features_df[label_col].notna() & features_df[label_col].ne("unknown")
    df = features_df[valid].copy()
    available_cols = [c for c in feature_cols if c in df.columns]

    X = df[available_cols].fillna(0).values
    y = df[label_col].values
    classes, counts = np.unique(y, return_counts=True)

    if len(classes) < 2:
        return {
            "task": task_name,
            "skipped": True,
            "reason": "Need at least 2 classes for supervised training",
            "classes": classes.tolist(),
            "model_path": None,
            "cv_f1_mean": 0.0,
            "cv_f1_std": 0.0,
        }

    min_class_count = int(np.min(counts))
    if min_class_count < 2:
        return {
            "task": task_name,
            "skipped": True,
            "reason": "Need at least 2 samples per class for cross-validation",
            "classes": classes.tolist(),
            "model_path": None,
            "cv_f1_mean": 0.0,
            "cv_f1_std": 0.0,
        }

    model = build_ensemble()
    n_splits = min(cv_folds, min_class_count)

    # Prefer speaker-group CV to avoid augmented-copy leakage across folds
    if group_col and group_col in df.columns and df[group_col].nunique() >= n_splits:
        groups = df[group_col].values
        cv = StratifiedGroupKFold(n_splits=n_splits)
        scores = cross_val_score(model, X, y, cv=cv, groups=groups, scoring="f1_weighted")
        cv_strategy = "StratifiedGroupKFold"
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        scores = cross_val_score(model, X, y, cv=cv, scoring="f1_weighted")
        cv_strategy = "StratifiedKFold"

    model.fit(X, y)

    model_path = MODELS_DIR / f"{task_name}_model.pkl"
    joblib.dump({
        "model": model,
        "feature_cols": available_cols,
        "classes": model.classes_.tolist() if hasattr(model, "classes_") else [],
        "cv_f1_mean": float(scores.mean()),
        "cv_f1_std": float(scores.std()),
        "cv_strategy": cv_strategy,
    }, model_path)

    return {
        "task": task_name,
        "model_path": str(model_path),
        "feature_cols": available_cols,
        "classes": model.classes_.tolist() if hasattr(model, "classes_") else [],
        "cv_f1_mean": round(float(scores.mean()), 4),
        "cv_f1_std": round(float(scores.std()), 4),
        "cv_strategy": cv_strategy,
    }


def predict_single(features: dict, task_name: str, model_path: str | Path | None = None) -> dict:
    path = Path(model_path) if model_path else MODELS_DIR / f"{task_name}_model.pkl"
    if not path.exists():
        return {"prediction": "unknown", "confidence": 0.0, "probabilities": {}, "error": "Model not trained"}

    saved = joblib.load(path)
    model = saved["model"]
    feature_cols = saved["feature_cols"]
    classes = saved.get("classes", [])

    X = np.array([[float(features.get(c, 0.0) or 0.0) for c in feature_cols]])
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
    # Prefer octave-jump-resistant median F0 when available
    f0 = float(features.get("f0_median_hz") or features.get("f0_mean_hz") or 0.0)
    f1 = float(features.get("f1_mean_hz", 0.0) or 0.0)
    f2 = float(features.get("f2_mean_hz", 0.0) or 0.0)
    jitter = float(features.get("jitter_local_pct", 0.0) or 0.0)
    shimmer = float(features.get("shimmer_local_db", 0.0) or 0.0)
    hnr = float(features.get("hnr_mean_db", 0.0) or 0.0)
    voiced = float(features.get("voiced_fraction", 0.0) or 0.0)
    pauses = int(features.get("pause_count", 0) or 0)
    duration = float(features.get("total_duration_sec", 0.0) or 0.0)

    # Insufficient voiced speech — do not fabricate age/gender/typicality
    if f0 <= 0.0 or (duration > 0 and voiced < 0.05):
        unknown_entry = {
            "prediction": "unknown",
            "confidence": 0.0,
            "probabilities": {},
            "source": "clinical_heuristic",
            "reason": "Insufficient voiced speech detected to classify reliably.",
        }
        return {"age": dict(unknown_entry), "gender": dict(unknown_entry), "typicality": dict(unknown_entry)}

    # Age group (adult vs child)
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

    # Gender profile (adults only — pre-pubertal voices overlap heavily)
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

    # Typicality screening based on literature thresholds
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
    """Run ML ensemble when trained models exist, else transparent heuristics."""
    fallback = heuristic_classification(features)

    age_res = predict_single(features, "age_classification")
    gender_res = predict_single(features, "gender_classification")
    typ_res = predict_single(features, "typicality_classification")

    used_ml = any(r.get("source") == "ensemble_ml" for r in (age_res, gender_res, typ_res))

    if age_res.get("prediction") == "unknown":
        age_res = fallback["age"]
    if gender_res.get("prediction") == "unknown":
        gender_res = fallback["gender"]
    if typ_res.get("prediction") == "unknown":
        typ_res = fallback["typicality"]

    # Safety override: never mark clear perturbation threshold breaches as typical
    jitter = float(features.get("jitter_local_pct", 0.0) or 0.0)
    shimmer = float(features.get("shimmer_local_db", 0.0) or 0.0)
    hnr = float(features.get("hnr_mean_db", 0.0) or 0.0)
    rule_atypical = (
        jitter > JITTER_LOCAL_CUTOFF_PCT
        or shimmer > SHIMMER_LOCAL_CUTOFF_DB
        or (0 < hnr < HNR_MIN_CUTOFF_DB)
    )
    if rule_atypical and typ_res.get("prediction") == "typical":
        typ_res = {
            **typ_res,
            "prediction": "atypical",
            "rule_override": True,
            "reason": f"Jitter={jitter:.2f}%, Shimmer={shimmer:.2f} dB, HNR={hnr:.1f} dB",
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


def train_all(features_df: pd.DataFrame) -> list[dict]:
    results = []

    if "age_label" in features_df.columns:
        results.append(train_classifier(features_df, AGE_FEATURES, "age_label", "age_classification"))

    if "gender_label" in features_df.columns:
        results.append(train_classifier(features_df, GENDER_FEATURES, "gender_label", "gender_classification"))

    if "jitter_local_pct" in features_df.columns:
        df = features_df.copy()
        df["typicality_label"] = df.apply(
            lambda row: "atypical" if (
                float(row.get("jitter_local_pct", 0) or 0) > JITTER_LOCAL_CUTOFF_PCT
                or float(row.get("shimmer_local_db", 0) or 0) > SHIMMER_LOCAL_CUTOFF_DB
                or (0 < float(row.get("hnr_mean_db", 0) or 0) < HNR_MIN_CUTOFF_DB)
            ) else "typical",
            axis=1,
        )
        results.append(train_classifier(df, ATYPICAL_FEATURES, "typicality_label", "typicality_classification"))

    return results
