"""Audio augmentation utility for expanding small training datasets cleanly.

Skips already-augmented files so repeated runs never compound duplicates.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

AUGMENTATIONS = [
    "pitch_up",
    "pitch_down",
    "time_stretch_fast",
    "time_stretch_slow",
    "add_noise",
    "pitch_up_noise",
    "pitch_down_noise",
]


def augment_one(y: np.ndarray, sr: int, aug_type: str) -> np.ndarray:
    if aug_type == "pitch_up":
        return librosa.effects.pitch_shift(y, sr=sr, n_steps=2.0)
    if aug_type == "pitch_down":
        return librosa.effects.pitch_shift(y, sr=sr, n_steps=-2.0)
    if aug_type == "time_stretch_fast":
        return librosa.effects.time_stretch(y, rate=1.1)
    if aug_type == "time_stretch_slow":
        return librosa.effects.time_stretch(y, rate=0.9)
    if aug_type == "add_noise":
        return np.clip(y + np.random.normal(0, 0.003, y.shape), -1.0, 1.0)
    if aug_type == "pitch_up_noise":
        return np.clip(librosa.effects.pitch_shift(y, sr=sr, n_steps=1.5) + np.random.normal(0, 0.002, y.shape), -1.0, 1.0)
    if aug_type == "pitch_down_noise":
        return np.clip(librosa.effects.pitch_shift(y, sr=sr, n_steps=-1.5) + np.random.normal(0, 0.002, y.shape), -1.0, 1.0)
    return y


def _is_augmented_name(stem: str) -> bool:
    return any(stem.endswith(f"_{aug}") for aug in AUGMENTATIONS)


def augment_dataset(input_dir: str, output_dir: str, augmentations: list[str] | None = None) -> int:
    """Create augmented WAV variants in output_dir without touching source files."""
    os.makedirs(output_dir, exist_ok=True)
    aug_list = augmentations or AUGMENTATIONS

    source_files = [
        f for f in sorted(os.listdir(input_dir))
        if f.lower().endswith(".wav") and not _is_augmented_name(Path(f).stem)
    ]
    total = 0

    for fname in source_files:
        src = os.path.join(input_dir, fname)
        base = Path(fname).stem
        y, sr = librosa.load(src, sr=16000, mono=True)
        sf.write(os.path.join(output_dir, fname), y, sr, subtype="PCM_16")
        total += 1

        for aug in aug_list:
            try:
                y_aug = augment_one(y, sr, aug)
                sf.write(os.path.join(output_dir, f"{base}_{aug}.wav"), y_aug, sr, subtype="PCM_16")
                total += 1
            except Exception as exc:
                print(f"  WARN {fname}/{aug}: {exc}")

    print(f"Augmented {len(source_files)} source files -> {total} total WAVs in {output_dir}")
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="datasets/processed")
    parser.add_argument("--output", default="datasets/augmented")
    args = parser.parse_args()
    augment_dataset(args.input, args.output)
