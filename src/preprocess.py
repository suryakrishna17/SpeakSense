"""Audio preprocessing and normalization helpers for SpeakSense.

Normalizes any supported audio format (WAV, WebM/Opus browser recordings,
MP3, M4A, FLAC, OGG, AAC) to mono 16 kHz PCM-16 WAV using soundfile/librosa,
falling back to imageio-ffmpeg when needed.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

TARGET_SR = 16000
MAX_DURATION_SEC = float(os.environ.get("SPEAKSENSE_MAX_DURATION_SEC", "300"))


def load_and_normalize(
    audio_path: str,
    target_sr: int = TARGET_SR,
    max_duration_sec: float | None = MAX_DURATION_SEC,
) -> tuple[np.ndarray, int]:
    """Load an audio file, trim to max_duration_sec, and normalize to mono 16 kHz."""
    # Fast path for standard mono/stereo 16 kHz WAV/FLAC via soundfile (avoids lazy librosa load)
    try:
        info = sf.info(audio_path)
        if info.samplerate == target_sr:
            max_frames = int(max_duration_sec * info.samplerate) if max_duration_sec else -1
            data, sr = sf.read(audio_path, frames=max_frames, dtype="float32", always_2d=False)
            y = np.mean(data, axis=1) if data.ndim > 1 else data
        else:
            raise RuntimeError("needs resample")
    except Exception:
        try:
            y, sr = librosa.load(
                audio_path,
                sr=target_sr,
                mono=True,
                duration=max_duration_sec,
            )
        except Exception:
            y, sr = _load_with_ffmpeg(audio_path, target_sr=target_sr, max_duration_sec=max_duration_sec)

    if y.size == 0:
        raise ValueError("Audio file contains no decodable samples.")

    # Guard against NaN/Inf in corrupted inputs
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = (y / peak) * 0.95

    return y, sr


def normalize_to_temp_wav(
    audio_path: str,
    target_sr: int = TARGET_SR,
    max_duration_sec: float | None = MAX_DURATION_SEC,
) -> tuple[str, np.ndarray, int]:
    """Normalize input audio and persist a clean PCM-16 mono WAV temp file.

    Caller is responsible for deleting the returned temp path.
    """
    y, sr = load_and_normalize(audio_path, target_sr=target_sr, max_duration_sec=max_duration_sec)
    fd, wav_path = tempfile.mkstemp(prefix="speaksense_", suffix=".wav")
    os.close(fd)
    try:
        sf.write(wav_path, y, sr, subtype="PCM_16")
    except Exception:
        if os.path.exists(wav_path):
            os.unlink(wav_path)
        raise
    return wav_path, y, sr


def _load_with_ffmpeg(
    audio_path: str,
    target_sr: int = TARGET_SR,
    max_duration_sec: float | None = MAX_DURATION_SEC,
) -> tuple[np.ndarray, int]:
    """Decode browser WebM/Opus, MP3, M4A, or mislabeled audio through imageio-ffmpeg."""
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError(
            "Unable to decode this audio format. Upload a standard WAV file or install imageio-ffmpeg."
        ) from exc

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    fd, tmp_wav = tempfile.mkstemp(prefix="speaksense_ff_", suffix=".wav")
    os.close(fd)

    cmd = [
        ffmpeg,
        "-y",
        "-i", audio_path,
        "-vn",
        "-ac", "1",
        "-ar", str(target_sr),
        "-acodec", "pcm_s16le",
    ]
    if max_duration_sec is not None:
        cmd.extend(["-t", str(max_duration_sec)])
    cmd.append(tmp_wav)

    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode != 0:
            raise ValueError("Audio file could not be decoded. Please upload a valid audio recording.")
        return librosa.load(tmp_wav, sr=target_sr, mono=True)
    finally:
        if os.path.exists(tmp_wav):
            os.unlink(tmp_wav)


def decode_labels_from_filename(filename: str) -> tuple[str, str]:
    """Infer age/gender labels from dataset filename convention (SampleNNX.wav).

    C = Child (<15), W = Adult Female (>18), M = Adult Male (>18).
    """
    stem = Path(filename).stem.upper()
    if not stem:
        return "unknown", "unknown"

    marker = stem[-1]
    if marker not in ("C", "W", "M") and len(stem) >= 2:
        marker = stem[-2]

    if marker == "C":
        return "child", "unknown"
    if marker == "W":
        return "adult", "female"
    if marker == "M":
        return "adult", "male"
    return "unknown", "unknown"


def preprocess_dataset(input_dir: str, output_dir: str) -> list[dict]:
    """Batch preprocess all audio files in input_dir into PCM-16 mono 16 kHz WAVs."""
    os.makedirs(output_dir, exist_ok=True)
    metadata: list[dict] = []

    for fname in sorted(os.listdir(input_dir)):
        if not fname.lower().endswith((".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm")):
            continue

        input_path = os.path.join(input_dir, fname)
        out_name = f"{Path(fname).stem}.wav"
        output_path = os.path.join(output_dir, out_name)

        try:
            y, sr = load_and_normalize(input_path, max_duration_sec=None)
            sf.write(output_path, y, sr, subtype="PCM_16")
            age_label, gender_label = decode_labels_from_filename(fname)
            metadata.append({
                "filename": out_name,
                "processed_path": output_path,
                "age_label": age_label,
                "gender_label": gender_label,
                "duration_sec": round(len(y) / sr, 2),
            })
        except Exception as exc:
            print(f"  ERROR {fname}: {exc}")

    print(f"Preprocessed {len(metadata)} files -> {output_dir}")
    return metadata


if __name__ == "__main__":
    preprocess_dataset("datasets/audio_samples", "datasets/processed")
