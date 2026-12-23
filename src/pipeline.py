"""CLI runner for SpeakSense training and single-file diagnostic inference."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from augment import AUGMENTATIONS
from classification import classify_speaker, train_all
from explainability import explain_all
from feature_extraction import extract_all_features, print_feature_catalogue
from preprocess import decode_labels_from_filename, normalize_to_temp_wav


def _speaker_group_from_filename(filename: str) -> str:
    """Strip augmentation suffixes so variants stay in the same CV group."""
    stem = Path(filename).stem
    for aug in sorted(AUGMENTATIONS, key=len, reverse=True):
        suffix = f"_{aug}"
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def run_training_pipeline(data_dir: str, extra_dir: str | None = None) -> pd.DataFrame:
    dirs = [data_dir] + ([extra_dir] if extra_dir and os.path.isdir(extra_dir) else [])
    seen: set[str] = set()
    records: list[dict] = []

    for d in dirs:
        for fname in sorted(os.listdir(d)):
            if not fname.lower().endswith(".wav") or fname in seen:
                continue
            seen.add(fname)
            fpath = os.path.join(d, fname)
            age_label, gender_label = decode_labels_from_filename(fname)
            try:
                feats = extract_all_features(fpath)
                feats["filename"] = fname
                feats["speaker_group"] = _speaker_group_from_filename(fname)
                feats["age_label"] = age_label
                feats["gender_label"] = gender_label
                records.append(feats)
            except Exception as exc:
                print(f"  ERROR {fname}: {exc}")

    df = pd.DataFrame(records)
    os.makedirs("outputs", exist_ok=True)
    df.to_csv("outputs/features.csv", index=False)
    results = train_all(df)
    for r in results:
        if r.get("skipped"):
            print(f"  SKIP {r['task']}: {r['reason']}")
        else:
            print(f"  OK   {r['task']}: CV F1={r['cv_f1_mean']:.3f}±{r['cv_f1_std']:.3f} ({r['cv_strategy']})")
    return df


def run_inference_pipeline(audio_path: str) -> dict:
    wav_path, y, sr = normalize_to_temp_wav(audio_path)
    try:
        extracted = extract_all_features(wav_path, y=y, sr=sr, include_contours=True)
        features = extracted["features"]
        classification = classify_speaker(features)
        explanation = explain_all(features, classification)
        result = {
            "file": os.path.basename(audio_path),
            "classification": classification,
            "explanation": explanation,
            "features": {k: v for k, v in features.items() if k != "filename"},
            "contours": extracted["contours"],
        }
    finally:
        if os.path.exists(wav_path):
            os.unlink(wav_path)

    os.makedirs("outputs", exist_ok=True)
    out_path = os.path.join("outputs", f"{Path(audio_path).stem}_result.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else int(o))
    print(f"Saved result -> {out_path}")
    print(f"Summary: {classification['summary']} ({classification['mode']})")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SpeakSense CLI")
    parser.add_argument("--file", help="Path to audio file for analysis")
    parser.add_argument("--data", help="Directory of processed WAV files for training")
    parser.add_argument("--augmented", help="Optional separate augmented WAV directory")
    parser.add_argument("--train", action="store_true", help="Train ensemble classifiers")
    parser.add_argument("--catalogue", action="store_true", help="Print acoustic feature catalogue")
    args = parser.parse_args()

    if args.catalogue:
        print_feature_catalogue()
    if args.train and args.data:
        run_training_pipeline(args.data, extra_dir=args.augmented)
    if args.file:
        run_inference_pipeline(args.file)
    if not any([args.file, args.train, args.catalogue]):
        parser.print_help()
