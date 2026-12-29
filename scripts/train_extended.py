"""Download real open datasets and train SpeakSense's extended screening ensembles:
  1. emotion_classification — RAVDESS speech (24 adult actors, 4 affective prosody states)
  2. parkinsons_research    — Italian Parkinson's Voice & Speech (age-matched Elderly HC vs PD)

Uses strict 5-fold speaker-disjoint StratifiedGroupKFold (zero speaker leakage) and
merges results cleanly into models/model_metrics.json without overwriting existing models.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from classification import (
    EMOTION_FEATURES,
    METRICS_PATH,
    PARKINSONS_FEATURES,
    train_classifier,
)
from feature_extraction import ALL_FEATURE_NAMES, TOTAL_FEATURES, extract_all_features
from preprocess import normalize_to_temp_wav

DATA_ROOT = ROOT / "datasets" / "extended"
RAVDESS_DIR = DATA_ROOT / "ravdess_emotion"
PD_DIR = DATA_ROOT / "italian_pd"

# 4 balanced affective prosody classes (more reliable across unseen speakers than 8 fine classes)
EMOTION_MAP = {
    "01": "calm_neutral",
    "02": "calm_neutral",
    "03": "happy_surprised",
    "08": "happy_surprised",
    "04": "sad_fearful",
    "06": "sad_fearful",
    "05": "angry",
}


def _fetch_file(url: str, dest: Path, retries: int = 3) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SpeakSense-Trainer/3.2"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            if len(data) < 400:
                continue
            dest.write_bytes(data)
            return True
        except Exception:
            if attempt < retries - 1:
                time.sleep(0.6 * (attempt + 1))
    return False


def download_ravdess_emotion(max_per_actor_class: int = 4) -> list[dict]:
    print("\n[1/2] Fetching balanced RAVDESS speech clips for emotion screening...")
    api_url = "https://huggingface.co/api/datasets/MahiA/RAVDESS"
    meta = json.loads(urllib.request.urlopen(api_url, timeout=20).read())
    wavs = sorted(s["rfilename"] for s in meta.get("siblings", []) if s["rfilename"].endswith(".wav"))

    buckets: dict[tuple[str, str], int] = {}
    jobs = []
    for rel in wavs:
        fname = rel.split("/")[-1]
        parts = fname.replace(".wav", "").split("-")
        # 03 = audio-only, 01 = speech (skip song=02)
        if len(parts) != 7 or parts[1] != "01":
            continue
        emo = EMOTION_MAP.get(parts[2])
        if not emo:
            continue
        actor = parts[6]
        key = (actor, emo)
        if buckets.get(key, 0) >= max_per_actor_class:
            continue
        buckets[key] = buckets.get(key, 0) + 1
        jobs.append({
            "url": f"https://huggingface.co/datasets/MahiA/RAVDESS/resolve/main/{urllib.parse.quote(rel)}",
            "path": RAVDESS_DIR / fname,
            "speaker_group": f"ravdess_actor{actor}",
            "label": emo,
            "task": "emotion",
        })

    ok: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_fetch_file, j["url"], j["path"]): j for j in jobs}
        for fut in concurrent.futures.as_completed(futs):
            if fut.result():
                ok.append(futs[fut])
    print(f"  Downloaded {len(ok)}/{len(jobs)} RAVDESS emotion WAVs.", flush=True)
    return ok


def download_italian_pd(max_per_speaker: int = 8) -> list[dict]:
    """Download age-matched Elderly Healthy Control vs People with Parkinson's disease."""
    print("\n[2/2] Fetching age-matched Italian Parkinson's Voice & Speech WAVs...")
    api_url = "https://huggingface.co/api/datasets/birgermoell/Italian_Parkinsons_Voice_and_Speech"
    meta = json.loads(urllib.request.urlopen(api_url, timeout=20).read())
    wavs = sorted(s["rfilename"] for s in meta.get("siblings", []) if s["rfilename"].lower().endswith(".wav"))

    # Prioritize read sentences (B1, B2, FB1, PR1) & sustained vowels (VA1, VO1)
    def priority(path_str: str) -> int:
        upper = Path(path_str).name.upper()
        for idx, prefix in enumerate(("B1", "B2", "FB1", "PR1", "VA1", "VO1", "VE1", "VI1", "VU1")):
            if upper.startswith(prefix):
                return idx
        return 20

    per_speaker: dict[str, list[tuple[int, str, str]]] = {}
    for rel in wavs:
        parts = rel.split("/")
        if len(parts) < 4:
            continue
        group_folder = parts[1]
        if "Elderly Healthy Control" in group_folder:
            label = "healthy_control"
            spk = f"it_hc_{parts[2]}"
        elif "Parkinson" in group_folder:
            label = "parkinson"
            spk = f"it_pd_{Path(rel).parent.name}"
        else:
            # Intentionally exclude Young Healthy Control to avoid age confounding!
            continue
        per_speaker.setdefault(spk, []).append((priority(rel), rel, label))

    jobs = []
    for spk, items in sorted(per_speaker.items()):
        items.sort(key=lambda x: (x[0], x[1]))
        for _, rel, label in items[:max_per_speaker]:
            safe_sub = spk.replace(" ", "_")
            safe_name = Path(rel).name.replace("..", ".").replace(" ", "_")
            jobs.append({
                "url": f"https://huggingface.co/datasets/birgermoell/Italian_Parkinsons_Voice_and_Speech/resolve/main/{urllib.parse.quote(rel)}",
                "path": PD_DIR / label / safe_sub / safe_name,
                "speaker_group": spk,
                "label": label,
                "task": "parkinsons",
            })

    ok: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_fetch_file, j["url"], j["path"]): j for j in jobs}
        for fut in concurrent.futures.as_completed(futs):
            if fut.result():
                ok.append(futs[fut])
    hc_spk = len({r["speaker_group"] for r in ok if r["label"] == "healthy_control"})
    pd_spk = len({r["speaker_group"] for r in ok if r["label"] == "parkinson"})
    print(f"  Downloaded {len(ok)}/{len(jobs)} Italian PD WAVs (HC={hc_spk} spk, PD={pd_spk} spk).", flush=True)
    return ok


def _extract_one(rec: dict) -> dict | None:
    wav_path = None
    try:
        wav_path, y, sr = normalize_to_temp_wav(str(rec["path"]), max_duration_sec=20.0)
        if len(y) / sr < 0.4:
            return None
        extracted = extract_all_features(wav_path, y=y, sr=sr, include_contours=False)
        feats = extracted["features"] if isinstance(extracted, dict) and "features" in extracted else extracted
        if float(feats.get("f0_median_hz", 0.0) or 0.0) <= 0.0:
            return None
        row = {k: feats.get(k, 0.0) for k in ALL_FEATURE_NAMES}
        row["speaker_group"] = rec["speaker_group"]
        row["label"] = rec["label"]
        row["filename"] = Path(rec["path"]).name
        return row
    except Exception as exc:
        print(f"  WARN {rec['path'].name}: {exc}", flush=True)
        return None
    finally:
        if wav_path and os.path.exists(wav_path):
            try:
                os.unlink(wav_path)
            except OSError:
                pass


def _extract_batch(records: list[dict], title: str) -> pd.DataFrame:
    print(f"\nExtracting {TOTAL_FEATURES} features for {title} ({len(records)} clips)...", flush=True)
    rows: list[dict] = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_extract_one, records):
            done += 1
            if res is not None:
                rows.append(res)
            if done % 80 == 0 or done == len(records):
                print(f"  {title}: {done}/{len(records)} ({len(rows)} valid)", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    emo_records = download_ravdess_emotion(max_per_actor_class=4)
    pd_records = download_italian_pd(max_per_speaker=8)

    emo_df = _extract_batch(emo_records, "Emotion (RAVDESS)")
    pd_df = _extract_batch(pd_records, "Parkinson's (Italian PD)")

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    emo_df.to_csv(DATA_ROOT / "emotion_features.csv", index=False)
    pd_df.to_csv(DATA_ROOT / "parkinsons_features.csv", index=False)

    print("\n" + "=" * 72)
    print("TRAINING EXTENDED ENSEMBLES (SPEAKER-DISJOINT 5-FOLD CV)")
    print("=" * 72)

    emo_res = train_classifier(
        emo_df,
        EMOTION_FEATURES,
        "label",
        "emotion_classification",
        cv_folds=5,
        group_col="speaker_group",
        dataset_note="RAVDESS Speech (24 actors, 4 affective prosody states)",
    )
    pd_res = train_classifier(
        pd_df,
        PARKINSONS_FEATURES,
        "label",
        "parkinsons_research",
        cv_folds=5,
        group_col="speaker_group",
        dataset_note="Italian Parkinson's Voice & Speech (age-matched Elderly HC vs PD — RESEARCH ONLY)",
    )

    for res in (emo_res, pd_res):
        if res.get("skipped"):
            print(f"  SKIP {res['task']}: {res['reason']}")
        else:
            print(
                f"  OK   {res['task']:<26} | n={res['samples']:<4} | spk={res['unique_speakers']:<3} "
                f"| Acc={res['accuracy']:.3f} | BalAcc={res['balanced_accuracy']:.3f} "
                f"| F1={res['f1_weighted']:.3f} | AUC={res['roc_auc']} | {res['model_size_kb']} KB"
            )
            print(f"       CV: {res['cv_strategy']} | Classes: {res['class_counts']}")
        # Strip absolute host path before writing tracked JSON
        res.pop("model_path", None)

    manifest = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}
    manifest.setdefault("models", {})
    manifest.setdefault("datasets", [])

    # Clean host paths from any older entries too
    for info in manifest["models"].values():
        if isinstance(info, dict):
            info.pop("model_path", None)

    manifest["models"]["emotion_classification"] = emo_res
    manifest["models"]["parkinsons_research"] = pd_res
    manifest["extended_trained_at"] = datetime.now(timezone.utc).isoformat()

    existing_repos = {d.get("repo") for d in manifest["datasets"]}
    if "birgermoell/Italian_Parkinsons_Voice_and_Speech" not in existing_repos:
        manifest["datasets"].append({
            "name": "Italian Parkinson's Voice & Speech",
            "repo": "birgermoell/Italian_Parkinsons_Voice_and_Speech",
            "role": "Age-matched Elderly HC vs Parkinson's (research-only screening)",
        })

    METRICS_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nUpdated {METRICS_PATH} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
