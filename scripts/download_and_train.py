"""Download real open speech datasets, extract 86 acoustic features, and train
SpeakSense's pure scikit-learn soft-voting production ensembles.

Datasets (all public, ungated, real ground-truth speaker labels):
  1. birgermoell/dysarthria (TORGO Clinical Subset, 400 WAVs, 15 speakers)
     -> typicality_classification (dysarthria=atypical vs healthy=typical)
     -> contributes to gender_classification & adult age_classification
  2. MahiA/RAVDESS (240 studio speech WAVs, 24 adult actors: 12M / 12F)
     -> gender_classification (male vs female) & adult age_classification
  3. ltuncay/chime-speechocean762-child-subset (real child speech utterances)
     -> child age_classification (child vs adult)

Evaluation uses strict speaker-disjoint StratifiedGroupKFold (zero speaker leakage).
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# Ensure Numba cache stays writable
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "speaksense_numba_cache"))

from classification import (
    AGE_FEATURES,
    ATYPICAL_FEATURES,
    GENDER_FEATURES,
    METRICS_PATH,
    train_classifier,
)
from feature_extraction import ALL_FEATURE_NAMES, TOTAL_FEATURES, extract_all_features
from preprocess import normalize_to_temp_wav

DATA_ROOT = ROOT / "datasets" / "open_speech"
TORGO_DIR = DATA_ROOT / "torgo"
RAVDESS_DIR = DATA_ROOT / "ravdess"
CHILD_DIR = DATA_ROOT / "speechocean_child"
FEATURES_CACHE = DATA_ROOT / "features_86.csv"


def _fetch_file(url: str, dest: Path, retries: int = 3) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SpeakSense-Trainer/3.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            if len(data) < 200:
                continue
            dest.write_bytes(data)
            return True
        except Exception:
            if attempt < retries - 1:
                time.sleep(0.8 * (attempt + 1))
    return False


def download_torgo_subset(max_per_bucket: int = 100) -> list[dict]:
    """Download all 400 WAVs from birgermoell/dysarthria (TORGO clinical subset)."""
    print("\n[1/4] Fetching TORGO clinical dysarthria subset (birgermoell/dysarthria)...")
    api_url = "https://huggingface.co/api/datasets/birgermoell/dysarthria"
    meta = json.loads(urllib.request.urlopen(api_url, timeout=20).read())
    wavs = [s["rfilename"] for s in meta["siblings"] if s["rfilename"].endswith(".wav")]

    jobs = []
    buckets: dict[str, int] = {}
    for rel in sorted(wavs):
        folder = rel.split("/")[0]
        if buckets.get(folder, 0) >= max_per_bucket:
            continue
        buckets[folder] = buckets.get(folder, 0) + 1
        fname = rel.split("/")[-1]
        speaker_id = f"torgo_{fname.split('_')[0]}"
        is_dys = folder.startswith("dysarthria_")
        gender = "female" if folder.endswith("_female") else "male"
        url = f"https://huggingface.co/datasets/birgermoell/dysarthria/resolve/main/{urllib.parse.quote(rel)}"
        dest = TORGO_DIR / folder / fname
        jobs.append({
            "url": url,
            "path": dest,
            "source": "torgo",
            "speaker_group": speaker_id,
            "typicality_label": "atypical" if is_dys else "typical",
            "gender_label": gender,
            "age_label": "adult",
        })

    ok_records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_fetch_file, j["url"], j["path"]): j for j in jobs}
        for fut in concurrent.futures.as_completed(futs):
            if fut.result():
                ok_records.append(futs[fut])
    print(f"  Downloaded/cached {len(ok_records)}/{len(jobs)} TORGO WAVs ({len(buckets)} buckets).")
    return ok_records


def download_ravdess_subset(clips_per_actor: int = 8) -> list[dict]:
    """Download balanced studio speech WAVs across all 24 RAVDESS adult actors (12M, 12F)."""
    print("\n[2/4] Fetching RAVDESS balanced adult speech subset (MahiA/RAVDESS)...")
    api_url = "https://huggingface.co/api/datasets/MahiA/RAVDESS"
    meta = json.loads(urllib.request.urlopen(api_url, timeout=20).read())
    wavs = sorted(s["rfilename"] for s in meta["siblings"] if s["rfilename"].endswith(".wav"))

    per_actor: dict[str, list[str]] = {}
    for rel in wavs:
        fname = rel.split("/")[-1]
        parts = fname.replace(".wav", "").split("-")
        # 03 = audio-only, 01 = speech (skip song=02)
        if len(parts) != 7 or parts[1] != "01":
            continue
        actor = parts[6]
        per_actor.setdefault(actor, []).append(rel)

    jobs = []
    for actor, files in sorted(per_actor.items()):
        # Pick evenly spaced clips across emotions & statements
        step = max(1, len(files) // clips_per_actor)
        picked = files[::step][:clips_per_actor]
        actor_num = int(actor)
        gender = "female" if actor_num % 2 == 0 else "male"
        for rel in picked:
            fname = rel.split("/")[-1]
            url = f"https://huggingface.co/datasets/MahiA/RAVDESS/resolve/main/{urllib.parse.quote(rel)}"
            dest = RAVDESS_DIR / fname
            jobs.append({
                "url": url,
                "path": dest,
                "source": "ravdess",
                "speaker_group": f"ravdess_actor{actor}",
                "typicality_label": "unknown",  # emotional acting, not clinical pathology
                "gender_label": gender,
                "age_label": "adult",
            })

    ok_records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_fetch_file, j["url"], j["path"]): j for j in jobs}
        for fut in concurrent.futures.as_completed(futs):
            if fut.result():
                ok_records.append(futs[fut])
    print(f"  Downloaded/cached {len(ok_records)}/{len(jobs)} RAVDESS WAVs ({len(per_actor)} actors).")
    return ok_records


def download_child_subset(target_clips: int = 232, max_per_speaker: int = 4) -> list[dict]:
    """Download SpeechOcean762 child shard tar (135 MB) keyed via manifest.jsonl (58 child speakers, ages 6–13)."""
    print("\n[3/4] Fetching SpeechOcean762 child speech subset via manifest.jsonl...")
    CHILD_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(CHILD_DIR.glob("spk*_*.wav"))
    if len(existing) >= 180:
        print(f"  Using {len(existing)} cached child audio clips.")
        return [
            {
                "path": p,
                "source": "speechocean762_child",
                "speaker_group": f"child_{p.stem.split('_')[0]}",
                "typicality_label": "unknown",
                "gender_label": "unknown",
                "age_label": "child",
            }
            for p in existing[:target_clips]
        ]

    for old in CHILD_DIR.glob("*"):
        if old.is_file():
            old.unlink()

    manifest_url = "https://huggingface.co/datasets/ltuncay/chime-speechocean762-child-subset/raw/main/manifest.jsonl"
    manifest_lines = urllib.request.urlopen(manifest_url, timeout=30).read().decode("utf-8", "ignore").splitlines()
    member_meta: dict[str, dict] = {}
    for line in manifest_lines:
        d = json.loads(line)
        if d.get("split") != "train":
            continue
        m = d.get("metadata", {})
        age = m.get("age")
        if age is not None and int(age) > 13:
            continue
        member_name = d.get("audio", {}).get("member", "")
        if member_name:
            member_meta[member_name] = {
                "speaker_id": str(m.get("speaker_id") or "unk"),
                "age": int(age) if age is not None else 0,
            }
    print(f"  Manifest matched {len(member_meta)} train child clips (age <= 13).")

    tar_path = DATA_ROOT / "speechocean_train.tar"
    if not tar_path.exists() or tar_path.stat().st_size < 50_000_000:
        url = "https://huggingface.co/datasets/ltuncay/chime-speechocean762-child-subset/resolve/main/data/train/shard-000001.tar"
        print("  Downloading shard-000001.tar (~135 MB)...")
        req = urllib.request.Request(url, headers={"User-Agent": "SpeakSense-Trainer/3.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(tar_path, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)

    spk_counts: dict[str, int] = {}
    records: list[dict] = []
    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if len(records) >= target_clips:
                break
            if not m.isfile():
                continue
            base = Path(m.name).name
            info = member_meta.get(base)
            if not info:
                continue
            spk = info["speaker_id"]
            if spk_counts.get(spk, 0) >= max_per_speaker:
                continue
            spk_counts[spk] = spk_counts.get(spk, 0) + 1
            afh = tf.extractfile(m)
            if afh is None:
                continue
            out_path = CHILD_DIR / f"spk{spk}_{spk_counts[spk]:02d}.wav"
            out_path.write_bytes(afh.read())
            records.append({
                "path": out_path,
                "source": "speechocean762_child",
                "speaker_group": f"child_spk{spk}",
                "typicality_label": "unknown",
                "gender_label": "unknown",
                "age_label": "child",
            })

    if tar_path.exists():
        tar_path.unlink()

    print(f"  Extracted {len(records)} child clips across {len(spk_counts)} unique child speakers.")
    return records


def _extract_one(rec: dict) -> dict | None:
    wav_path = None
    try:
        wav_path, y, sr = normalize_to_temp_wav(str(rec["path"]), max_duration_sec=20.0)
        if len(y) / sr < 0.4:
            return None
        feats = extract_all_features(wav_path, y=y, sr=sr, include_contours=False)
        if float(feats.get("f0_median_hz", 0.0) or 0.0) <= 0.0:
            return None
        row = {k: feats.get(k, 0.0) for k in ALL_FEATURE_NAMES}
        row.update({
            "filename": Path(rec["path"]).name,
            "source": rec["source"],
            "speaker_group": rec["speaker_group"],
            "age_label": rec["age_label"],
            "gender_label": rec["gender_label"],
            "typicality_label": rec["typicality_label"],
        })
        return row
    except Exception:
        return None
    finally:
        if wav_path and os.path.exists(wav_path):
            try:
                os.unlink(wav_path)
            except OSError:
                pass


def main() -> None:
    t_start = time.time()
    cached_df = pd.DataFrame()
    if FEATURES_CACHE.exists():
        prev = pd.read_csv(FEATURES_CACHE)
        cached_df = prev[prev["source"].isin(["torgo", "ravdess"])].copy()
        print(f"Reusing {len(cached_df)} cached TORGO + RAVDESS feature rows from {FEATURES_CACHE}.")

    if len(cached_df) >= 500:
        to_extract = download_child_subset()
    else:
        to_extract = download_torgo_subset() + download_ravdess_subset() + download_child_subset()

    print(f"\n[4/4] Extracting {TOTAL_FEATURES} acoustic features from {len(to_extract)} audio clips...")
    # Warm up lazy librosa once in main process before fanning out
    sample_wav = ROOT / "sample.wav"
    if sample_wav.exists():
        extract_all_features(str(sample_wav))

    rows: list[dict] = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_extract_one, to_extract):
            done += 1
            if res is not None:
                rows.append(res)
            if done % 60 == 0 or done == len(to_extract):
                print(f"  Progress: {done}/{len(to_extract)} ({len(rows)} valid voiced clips)", flush=True)

    new_df = pd.DataFrame(rows)
    df = pd.concat([cached_df, new_df], ignore_index=True) if len(cached_df) else new_df
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURES_CACHE, index=False)
    print(f"\nSaved extracted dataset -> {FEATURES_CACHE} ({len(df)} total rows)")

    print("\n" + "=" * 68)
    print("TRAINING PURE SCIKIT-LEARN SOFT-VOTING ENSEMBLES (SPEAKER-DISJOINT CV)")
    print("=" * 68)

    task_specs = [
        (
            "age_classification",
            AGE_FEATURES,
            "age_label",
            "SpeechOcean762 (child) vs RAVDESS + healthy TORGO (adult)",
        ),
        (
            "gender_classification",
            GENDER_FEATURES,
            "gender_label",
            "RAVDESS (24 actors) + TORGO (15 speakers)",
        ),
        (
            "typicality_classification",
            ATYPICAL_FEATURES,
            "typicality_label",
            "TORGO Clinical Dysarthria Database (birgermoell/dysarthria, 15 speakers)",
        ),
    ]

    # Balance age training pool so adult doesn't overwhelm child
    summary_models: dict[str, dict] = {}
    for task_name, feat_cols, label_col, ds_note in task_specs:
        task_df = df.copy()
        if task_name == "age_classification":
            adults = task_df[(task_df["age_label"] == "adult") & (task_df["typicality_label"] != "atypical")]
            kids = task_df[task_df["age_label"] == "child"]
            if len(kids) > 0 and len(adults) > len(kids) * 1.5:
                adults = adults.sample(n=min(len(adults), int(len(kids) * 1.2)), random_state=42)
            task_df = pd.concat([adults, kids], ignore_index=True)

        res = train_classifier(
            task_df,
            feat_cols,
            label_col,
            task_name,
            cv_folds=5,
            group_col="speaker_group",
            dataset_note=ds_note,
        )
        summary_models[task_name] = res
        if res.get("skipped"):
            print(f"  SKIP {task_name}: {res['reason']}")
        else:
            print(
                f"  OK   {task_name:<26} | n={res['samples']:<4} | spk={res['unique_speakers']:<3} "
                f"| Acc={res['accuracy']:.3f} | BalAcc={res['balanced_accuracy']:.3f} "
                f"| F1={res['f1_weighted']:.3f} | AUC={res['roc_auc']} | {res['model_size_kb']} KB"
            )
            print(f"       CV: {res['cv_strategy']} | Classes: {res['class_counts']}")

    manifest = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "total_features": TOTAL_FEATURES,
        "stack": "RandomForest + HistGradientBoosting + RBF-SVM (pure scikit-learn soft voting)",
        "cv_policy": "Speaker-disjoint StratifiedGroupKFold (zero speaker leakage)",
        "datasets": [
            {"name": "TORGO Clinical Subset", "repo": "birgermoell/dysarthria", "role": "Dysarthria vs healthy + gender + adult"},
            {"name": "RAVDESS Speech", "repo": "MahiA/RAVDESS", "role": "Balanced adult male/female speech (24 actors)"},
            {"name": "SpeechOcean762 Child Subset", "repo": "ltuncay/chime-speechocean762-child-subset", "role": "Child speech"},
        ],
        "models": summary_models,
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    METRICS_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved model metrics card -> {METRICS_PATH}")
    print(f"Total pipeline time: {manifest['elapsed_sec']}s")


if __name__ == "__main__":
    main()
