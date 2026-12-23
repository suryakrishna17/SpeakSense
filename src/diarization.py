"""Optional pyannote.audio speaker diarization for local / GPU deployments."""

from __future__ import annotations

import os
import tempfile

import soundfile as sf


def get_diarization_pipeline(hf_token: str):
    """Load pyannote/speaker-diarization-3.1 across pyannote 3.x and 4.x."""
    import torch
    from pyannote.audio import Pipeline

    model_id = "pyannote/speaker-diarization-3.1"
    try:
        pipeline = Pipeline.from_pretrained(model_id, token=hf_token)
    except TypeError:
        pipeline = Pipeline.from_pretrained(model_id, use_auth_token=hf_token)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline.to(device)
    return pipeline


def diarize_audio(
    audio_path: str,
    pipeline,
    output_dir: str | None = None,
    min_speakers: int = 1,
    max_speakers: int = 5,
) -> list[dict]:
    """Run speaker diarization and write per-turn WAV snippets for transcription."""
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="speaksense_diar_")
    os.makedirs(output_dir, exist_ok=True)

    diarization = pipeline(audio_path, min_speakers=min_speakers, max_speakers=max_speakers)
    audio, sr = sf.read(audio_path)

    segments: list[dict] = []
    speaker_map: dict[str, str] = {}
    counter = 1

    for turn, _, speaker in diarization.itertracks(yield_label=True):
        if speaker not in speaker_map:
            speaker_map[speaker] = f"speaker-{counter}"
            counter += 1
        label = speaker_map[speaker]

        start_sample = max(0, int(turn.start * sr))
        end_sample = min(len(audio), int(turn.end * sr))
        if end_sample <= start_sample:
            continue

        seg_path = os.path.join(output_dir, f"{label}_{turn.start:.2f}-{turn.end:.2f}.wav")
        sf.write(seg_path, audio[start_sample:end_sample], sr)

        segments.append({
            "speaker": label,
            "start": round(float(turn.start), 3),
            "end": round(float(turn.end), 3),
            "duration": round(float(turn.end - turn.start), 3),
            "segment_file": seg_path,
        })

    return segments


def format_diarization_output(segments: list[dict]) -> str:
    lines = []
    for seg in sorted(segments, key=lambda x: x["start"]):
        lines.append(f"[{seg['start']:06.2f}s -> {seg['end']:06.2f}s]  {seg['speaker']}")
    return "\n".join(lines)
