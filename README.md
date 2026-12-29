<div align="center">

  [![Typing SVG](https://readme-typing-svg.demolab.com?font=Fahkwang&weight=700&size=27&pause=1000&color=0F766E&center=true&vCenter=true&width=860&lines=SpeakSense+%E2%80%94+Universal+Speech+Diagnostic+Engine;86+Language-Agnostic+Acoustic+Features+%26+Quality+Gating;99%2B+Language+Whisper+ASR+%26+Instant+English+Translation;FastAPI+%E2%80%A2+Praat+C%2B%2B+%E2%80%A2+Groq+Whisper+%E2%80%A2+React+19)](https://git.io/typing-svg)

  <br>

  *Language-Agnostic Clinical Speech Screening, Perturbation Telemetry & Multilingual Transcription Platform.*
  <br>
  **Live Frontend:** [speak-sense-eight.vercel.app](https://speak-sense-eight.vercel.app) &nbsp;·&nbsp; **Live API:** [speaksense-api-5zug.onrender.com](https://speaksense-api-5zug.onrender.com/health)

  <br>

  [![Deployed on Vercel](https://img.shields.io/badge/Frontend-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://speak-sense-eight.vercel.app)
  [![Backend on Render](https://img.shields.io/badge/Backend-Render-46E3B7?style=for-the-badge&logo=render&logoColor=black)](https://speaksense-api-5zug.onrender.com/health)
  [![CI](https://img.shields.io/github/actions/workflow/status/suryakrishna17/SpeakSense/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI)](https://github.com/suryakrishna17/SpeakSense/actions)
  [![Python](https://img.shields.io/badge/Python_3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
  [![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
  [![React](https://img.shields.io/badge/React_19-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)](https://react.dev/)
  [![Vite](https://img.shields.io/badge/Vite_8-646CFF?style=for-the-badge&logo=vite&logoColor=white)](https://vite.dev/)
  [![Groq Whisper](https://img.shields.io/badge/Groq-Whisper_Large_v3_Turbo-F55036?style=for-the-badge)](https://groq.com/)
  [![Docker](https://img.shields.io/badge/Container-Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

</div>

---

## ⚡ The Challenge: Clinical Speech Screening Bottleneck

Speech-language pathologists (SLPs) and assistive-health teams rely on objective vocal biomarkers to screen voice instability, hoarseness, dysarthria, and neurological speech changes — yet real-world speech tooling breaks down in four ways:

- **Single-Language Lock-In:** Most student and clinical prototypes assume English or one regional language, ignoring multilingual patients, code-switching, and RTL scripts.
- **Unvalidated Mic Conditions:** Background noise, clipping, or short utterances silently inflate jitter and shimmer measurements — producing false-positive clinical alerts when no recording quality gate exists.
- **Opaque & Fragile DSP Pipelines:** Heavy PyTorch/Whisper stacks crash on low-memory cloud tiers (`512 MB RAM`), while subtle API bugs (such as treating Praat's dimensionless shimmer ratio as decibels) corrupt acoustic cutoffs.
- **Broken Non-Latin PDF Reporting:** Standard server PDF base fonts render Kannada, Hindi, Tamil, Arabic, Chinese, and Japanese transcripts as blank squares or tofu glyphs.

---

## 🛡️ The Solution: SpeakSense v3

**SpeakSense** is an end-to-end, **language-agnostic speech diagnostic and acoustic telemetry engine** engineered for accuracy, universal accessibility, and low-footprint production hosting.

It unifies **three complementary layers** inside a calm **Warm Editorial Light** clinical interface (`Newsreader` + `DM Sans` + `JetBrains Mono`):

1. **86-Parameter Acoustic Engine (`Praat C++` + pure `NumPy`/`SciPy`)** — zero `librosa`/`numba`/`llvmlite` overhead. Extracts universal vocal-tract physics (F0 median/IQR, jitter, true **dB** shimmer via `local_dB`, HNR, formants + dispersion, MFCCs, spectral contrast, energy entropy, SNR, and envelope-peak syllable rate) in **~0.5–0.65 seconds** locally for a 30-second recording.
2. **Automatic Recording Quality Gate & Composite Screening Index** — grades SNR, clipping, duration, and voicing *before* flagging voice quality, paired with a transparent 0–100 composite index (*Stability, Clarity, Fluency, Resonance, Projection*).
3. **Universal 99+ Language Transcription & English Translation (`Groq Whisper`)** — zero-RAM cloud ASR supporting auto-detection, 34+ curated global & South Asian languages, arbitrary ISO 639-1 codes, direct speech-to-English translation, automatic RTL layout (`dir="auto"`), and **TXT / SRT / VTT / JSON / CSV / Unicode PDF** exports.

---

## ⚙️ The 5 Pillars of Universal Acoustic Intelligence

| Intelligence Pillar | What It Automates | Engineering Impact |
|---|---|---|
| **1. Praat C++ Clinical DSP** | Normalizes any codec (`WAV`, `MP3`, `M4A`, `WebM`, `OGG`, `FLAC`, `OPUS`) to 16 kHz mono PCM-16 WAV and extracts 86 features in one Praat pass. | **224× faster** pitch tracking (`23 ms` vs `5.16 s`) vs `librosa.pyin`; fixes the classic shimmer ratio vs `local_dB` cutoff bug. |
| **2. Signal Quality Gating** | Computes estimated SNR (90th/10th percentile RMS), peak clipping ratio, duration, and voiced speech ratio on every upload. | Prevents noisy, short, or clipped recordings from silently producing false perturbation alerts (`good` / `fair` / `poor`). |
| **3. 99+ Language Speech AI** | Routes audio through Groq Whisper Large v3 Turbo (`auto` default) with local `faster-whisper` and optional `pyannote.audio` fallbacks. | Zero server RAM overhead on Render Free; transcribes **any language** and translates directly to English via `POST /translate`. |
| **4. Transparent Explainability** | Evaluates 8 literature reference range tracks, generates grounded clinical narratives, and renders TreeSHAP / RF drivers when ML weights are loaded. | Never hides behind black-box verdicts; clearly labels `Ensemble ML` vs `Clinical Threshold Heuristic` inference mode. |
| **5. Production Resilience & Security** | Sliding-window per-IP rate limiting, security headers, `X-Request-ID` tracing, React `ErrorBoundary`, Groq retry/backoff, and gated training routes. | Hardened against abuse, malformed uploads, cold-start timeouts, and stateless container disk leaks. |

---

## 🖥️ Core Workspaces

### 1. Analyze — Acoustic Screening Desk
The centerpiece clinical workspace combining live input, signal quality verification, and multi-tab diagnostics:
- **Flexible Audio Input:** Drag-and-drop upload (`up to 25 MB`), live microphone capture with real-time level meter and codec-accurate MIME handling, **one-click Try Sample** demo button, and retina-crisp playback spectrum bars.
- **Verdict & Composite Index:** Displays Screening Status (*Typical*, *Atypical*, *Insufficient Voiced Speech*), Age Group, Pitch Profile, Signal Quality badge (`SNR dB`), and a 0–100 Composite Voice Screening Index across 5 sub-scores.
- **Diagnostic Views:**
  - **Overview:** Amplitude waveform envelope, interactive **F0 pitch contour** with shaded 85–255 Hz adult reference band, dBFS energy envelope, 6-axis Acoustic Balance radar, and plain-English clinical narrative.
  - **Clinical Checks:** Visual horizontal reference-range tracks showing exact measured placement relative to literature cutoffs.
  - **Model Drivers:** TreeSHAP / Random Forest feature attributions when trained `.pkl` ensembles are present (transparent heuristic note otherwise).
  - **MFCC Timbre:** 13-band Mel-frequency cepstral bar profile.
  - **All Parameters:** Searchable, category-filterable table of **all 86 extracted features** with 1-click CSV export.
- **Multilingual Transcript Panel:** Auto-detects across 99+ Whisper languages, translates any spoken language straight to English, renders RTL scripts natively (`dir="auto"`), computes **word count & WPM**, and exports **Copy / TXT / SRT / VTT**.

### 2. Compare — Side-by-Side Tracking
Select any two completed screenings from local history to overlay their 6-axis balance radar plots and inspect exact numeric deltas (`B − A`) across pitch, variability, jitter, shimmer, HNR, voicing, pauses, formants, and spectral brightness.

### 3. Parameters — Live Acoustic Catalogue
Directly backed by `GET /features/catalogue`, documenting all **9 acoustic families (86 parameters)** with units, physiological descriptions, and clinical relevance.

### 4. History — Private Local Archive
Stores your last 10 screenings privately inside browser `localStorage` (no third-party database tracking) for instant reload, comparison, or deletion.

---

## 🧠 End-to-End Pipeline & Architecture

```mermaid
flowchart TD
    A["Audio Upload / Live Mic / Built-In Sample"] --> B["Stream Validation + Rate Limiter + X-Request-ID"]
    B --> C["preprocess.py: soundfile Fast Path / FFmpeg Normalize (16 kHz Mono PCM-16)"]
    C --> D["feature_extraction.py: Praat C++ (F0, Jitter, Shimmer dB, HNR, Formants) + Librosa (MFCC, Spectral)"]
    D --> E["86 Features + Downsampled Contours + Recording Quality Gate"]
    E --> F["classification.py: RF+XGB+SVM Ensemble OR Clinical Threshold Heuristic"]
    F --> G["explainability.py: Composite Index + Reference Checks + Narrative / SHAP"]
    C --> H{"Speech Pipeline"}
    H -->|"POST /transcribe"| I["Groq Whisper Large v3 Turbo (99+ langs) / local faster-whisper"]
    H -->|"POST /translate"| J["Groq Whisper Translation -> English"]
    G --> K["React 19 Warm Editorial Light Dashboard"]
    I --> K
    J --> K
    K --> L["Exports: In-Memory ReportLab PDF · Unicode Print PDF · JSON · CSV · TXT · SRT · VTT"]
```

---

## 🌐 Universal Language Support

Because human vocal-tract physics (F0, jitter, shimmer, HNR, formants, MFCCs, and envelope syllable rate) are **completely language-independent**, SpeakSense's 86-feature acoustic analysis works on **every spoken language** out of the box.

For speech-to-text (`POST /transcribe`), the default **`auto`** mode automatically detects across **99+ Whisper languages**. The UI provides quick selection across **34 curated languages** *(and the API accepts any valid 2-letter ISO 639-1 code)*:

| Region | Languages |
|---|---|
| **Global** | Auto-detect (`auto`), English (`en`), Spanish (`es`), French (`fr`), German (`de`), Portuguese (`pt`), Italian (`it`), Dutch (`nl`), Russian (`ru`), Ukrainian (`uk`), Polish (`pl`), Swedish (`sv`), Greek (`el`), Turkish (`tr`) |
| **South Asian** | Hindi (`hi`), Kannada (`kn`), Tamil (`ta`), Telugu (`te`), Malayalam (`ml`), Marathi (`mr`), Bengali (`bn`), Gujarati (`gu`), Punjabi (`pa`), Urdu (`ur` · RTL) |
| **East / SE Asia** | Chinese Mandarin (`zh`), Japanese (`ja`), Korean (`ko`), Vietnamese (`vi`), Thai (`th`), Indonesian (`id`) |
| **Middle East & Africa** | Arabic (`ar` · RTL), Persian (`fa` · RTL), Hebrew (`he` · RTL), Swahili (`sw`) |

> **Full Unicode Reporting:** Use **Unicode PDF** (native browser `@media print` layout) to save clean PDFs containing **any world script** — including Kannada, Devanagari, Tamil, Arabic, Hebrew, CJK, and Cyrillic — with zero missing glyphs.

---

## 🔒 Trust Model, Clinical Boundaries & Security

> [!IMPORTANT]
> **Screening Disclaimer & Production Safeguards:**
> - **Not a Medical Diagnosis:** SpeakSense is an AI-assisted acoustic screening and telemetry tool intended for assistive review, research, and education. All flagged findings should be interpreted by a qualified speech-language pathologist (SLP).
> - **Honest Inference Labeling:** When trained `.pkl` ensemble weights are not mounted in `models/`, every response explicitly marks `model_mode: "clinical_heuristic"` and surfaces the exact literature thresholds used.
> - **Composite Index Note:** The 0–100 Voice Screening Index is a transparent, non-calibrated composite summary for relative tracking and triage — never a clinically validated diagnostic score.
> - **Security Hardening:** Sliding-window per-IP rate limiting (`30 POST/min`, `180 GET/min`), streaming upload size caps (`25 MB` default), audio duration capping (`180 s` on Render), filename basename sanitization, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy: microphone=(self)`, `X-Request-ID` tracing, and training routes gated off (`403`) unless `SPEAKSENSE_ENABLE_TRAINING=true`.

---

## 💡 Engineering Comparison

| Dimension | Generic Speech-to-Text API | Single-Language Screening App | Black-Box Audio CNN | **SpeakSense v3** |
|---|---|---|---|---|
| **Language Coverage** | Text only | 1–2 languages | Training-set dependent | **✅ 99+ languages + English translation + RTL** |
| **Acoustic Biomarkers** | ❌ None | Basic pitch/MFCC | Uninterpretable embeddings | **✅ 86 features (Praat true dB shimmer, HNR, formants, syllable rate)** |
| **Signal Quality Gate** | ❌ None | ❌ None | ❌ None | **✅ Automatic SNR, clipping, duration & voicing check** |
| **Cloud Free-Tier Viable** | Paid per minute | OOM on PyTorch/Whisper | Needs GPU | **✅ Runs lean on Render Free (512 MB RAM, 0.1 vCPU)** |
| **In-Browser Pitch Telemetry** | ❌ None | Static PNG | ❌ None | **✅ Interactive waveform, F0 contour, energy & radar plots** |
| **Unicode PDF / Exports** | Plain text | Broken non-Latin glyphs | ❌ None | **✅ Unicode Print PDF + ReportLab PDF + SRT/VTT/TXT/JSON/CSV** |
| **API Hardening & CI** | Varies | Rare | Rare | **✅ Rate limiter, security headers, Docker & GitHub Actions CI** |

---

## 📊 Trained Model Benchmarks (Speaker-Disjoint CV)

Five pure `scikit-learn` soft-voting ensembles (`RandomForestClassifier` + `HistGradientBoostingClassifier` + `RBF-SVM`, **2.09 MB total** compressed in `models/`) trained on real, ungated open speech datasets and evaluated with strict **speaker-disjoint 5-fold `StratifiedGroupKFold`** (zero speaker leakage across folds):

| Model | Dataset Source | Samples | Speakers | Balanced Acc | Weighted F1 | ROC-AUC | Size |
|---|---|---:|---:|---:|---:|---:|---:|
| **`age_classification`** *(Adult vs Child)* | SpeechOcean762 (ages 6–13) vs RAVDESS + healthy TORGO | 475 | 85 | **96.6%** | **96.6%** | **0.9965** | 274.3 KB |
| **`gender_classification`** *(Male vs Female)* | RAVDESS (24 actors) + TORGO (15 speakers) | 591 | 39 | **92.5%** | **92.5%** | **0.9753** | 332.9 KB |
| **`typicality_classification`** *(Dysarthria vs Healthy)* | TORGO Clinical Subset (`birgermoell/dysarthria`) | 399 | 15 | 60.9% | 60.5% | 0.6305 | 383.4 KB |
| **`emotion_classification`** *(4-Class Affective Prosody)* | RAVDESS Speech (`MahiA/RAVDESS`) | 384 | 24 | 52.9% | 52.1% | — *(4-class)* | 847.3 KB |
| **`parkinsons_research`** *(RESEARCH ONLY)* | Italian Parkinson's Voice & Speech (Elderly HC vs PD, 15 non-MFCC features) | 368 | 46 | 90.8%* | 90.8%* | 0.9520* | 253.7 KB |

> **Honest Clinical & Data-Bias Notes:**
> - **Dysarthria (`typicality_classification`):** Speaker-disjoint ablation on TORGO (15 speakers) showed raw MFCCs/spectral features overfit speaker/mic identity (`AUC 0.497`), so the model uses 5 universal timing/voicing features (`AUC 0.6305`). Treat as an exploratory triage flag only.
> - **Affective Prosody (`emotion_classification`):** 4-class acted speech prosody (`calm_neutral`, `happy_surprised`, `sad_fearful`, `angry`; chance = `25%`). Captures vocal energy/pitch contour, not mental health.
> - **Parkinson's Proxy (`parkinsons_research` — *RESEARCH ONLY*):** Even after removing MFCC/spectral room-tone features, a dataset audit revealed **inverted session acoustics** in the Italian PD corpus (`healthy_control` mean HNR `16.6 dB` / shimmer `0.87 dB` vs `parkinson` HNR `20.8 dB` / shimmer `0.65 dB`). That high CV score reflects cohort recording differences and **must not** be interpreted as medical risk on external microphones.
> - **Rule-Based Screening Proxies:** **Vocal Fatigue / Hoarseness Risk** (`0–100` + longitudinal Compare trend alerts) and **Disfluency Timing** (pause/block proxies) use transparent acoustic formulas — zero fabricated ML claims.

Reproduce with `python scripts/download_and_train.py` and `python scripts/train_extended.py`, or inspect live confusion matrices and caveats in the **Models** tab (`GET /models/metrics`).

---

## 📊 Acoustic Parameter Taxonomy (`86` Parameters)

| Family | Count | Unit | Primary Role |
|---|---:|---|---|
| **MFCCs** | 39 | cepstral coeff. | 13 means, 13 stds, 13 delta means — vocal tract timbre |
| **Pitch (F0)** | 7 | Hz | Mean, **median**, **IQR**, std, min, max, range (Praat autocorrelation) |
| **Jitter** | 3 | % | Local (`>1.04%` cutoff), RAP, PPQ5 — pitch period instability |
| **Shimmer** | 3 | dB / % | Local in **true dB** (`>0.35 dB` cutoff), APQ3, APQ5 — voice roughness |
| **HNR** | 1 | dB | Harmonics-to-Noise Ratio (`<15–20 dB` suggests breathiness/hoarseness) |
| **Spectral Features** | 13 | Hz / dB | Centroid (mean/std), bandwidth, rolloff, ZCR (mean/std), 7 contrast bands |
| **Formants** | 5 | Hz | F1/F2/F3 means + F1/F2 dispersion (vowel space spread) |
| **Energy & Signal Quality** | 6 | amp. / dB | RMS (mean/std/max), energy entropy, estimated SNR, clipping ratio |
| **Temporal & Prosodic** | 9 | sec / Hz | Pauses (count/avg/max), voiced & total duration, voiced fraction, pause/syllable/articulation rates |
| **Total** | **86** | — | **100% language-agnostic** |

---

## 🛠️ Technology Stack

<p align="center">
  <a href="https://skillicons.dev">
    <img src="https://skillicons.dev/icons?i=python,fastapi,react,vite,css,docker,githubactions,vercel,git&theme=light" alt="Tech Stack Icons" />
  </a>
</p>

| Component | Technology | Role |
|---|---|---|
| **Frontend** | React 19, Vite 8, Recharts 3, Lucide Icons | Warm Editorial Light clinical studio, interactive charts, `ErrorBoundary`, `@media print` |
| **Backend API** | Python 3.11, FastAPI, Uvicorn, Pydantic | Sync DSP worker threads, rate limiting, security headers, streaming PDF |
| **Acoustic DSP** | Praat (`praat-parselmouth`), Librosa, SciPy, NumPy, SoundFile | 86-feature extraction, C++ F0 autocorrelation, quality gate, contours |
| **Media Decoding** | `imageio-ffmpeg` | Transparent normalization of browser `WebM/Opus`, `MP3`, `M4A`, `OGG`, `AAC` |
| **Speech AI** | Groq Whisper Large v3 Turbo + optional local `faster-whisper` / `pyannote` | 99+ language transcription, English translation, optional speaker diarization |
| **ML & Reporting** | scikit-learn, XGBoost (lazy import), SHAP (optional), ReportLab | Ensemble training, speaker-grouped CV, in-memory PDF export |
| **Infra & CI** | Render Blueprint, Vercel, Docker, GitHub Actions | Zero-config cloud deployment & automated PR verification |

---

## 🚀 Quick Start

### Option A — Docker
```bash
git clone https://github.com/suryakrishna17/SpeakSense.git
cd SpeakSense
docker build -t speaksense-api .
docker run --rm -p 8000:8000 -e GROQ_API_KEY="gsk_your_key" speaksense-api
```

### Option B — Local Development
```bash
# 1. Backend
git clone https://github.com/suryakrishna17/SpeakSense.git
cd SpeakSense
pip install -r requirements.txt
# Optional for local training / offline Whisper / pyannote diarization:
# pip install -r requirements-ml.txt

uvicorn src.api:app --reload --port 8000

# 2. Frontend (separate terminal)
cd frontend
npm install
npm run dev
```
Open **`http://localhost:5173`** (Swagger API docs at **`http://localhost:8000/docs`**).

---

## ☁️ Production Deployment (Render + Vercel)

### Backend → Render (Free Tier)
1. Click **New → Blueprint** in Render and select `suryakrishna17/SpeakSense` ([`render.yaml`](render.yaml) auto-configures Python `3.11.11`, lean [`requirements.txt`](requirements.txt), health check `/health`, and Uvicorn).
2. Configure environment variables:
   - `SPEAKSENSE_CORS_ORIGINS`: your Vercel production URL (e.g. `https://speak-sense-eight.vercel.app`)
   - `GROQ_API_KEY`: free key from [console.groq.com/keys](https://console.groq.com/keys) *(enables 99+ language transcription & English translation with zero RAM cost)*
   - `SPEAKSENSE_ENABLE_TRAINING`: `false` *(keeps training routes locked in production)*

### Frontend → Vercel
1. Import `suryakrishna17/SpeakSense` in Vercel with **Root Directory** set to `frontend` ([`frontend/vercel.json`](frontend/vercel.json) configures Vite SPA rewrites).
2. Add environment variable `VITE_API_URL` set to your Render URL (no trailing slash).
3. Deploy!

---

## 🧪 Automated Testing & CI

```bash
# Run full backend verification suite (7/7 checks)
python tests/test_backend.py

# Frontend lint & production build
cd frontend
npm run lint
npm run build
```

Every push and pull request runs GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) covering backend API tests, security headers, quality gating, ESLint, and Vite production build.

---

## 📈 Evolution (v1 → v3)

| Metric / Capability | v1 (Original Hackathon POC) | **v3 (Current Production)** |
|---|---|---|
| Acoustic features extracted & returned | 11 shown of ~71 | **86 extracted, returned, searchable & CSV-exportable** |
| Shimmer measurement | Dimensionless ratio mislabeled as dB (`0.065`) | **True Praat `local_dB` (`0.69 dB` on `sample.wav`)** |
| Local `/analyze` latency (30s WAV) | ~43.7 s (`librosa.pyin` cold) | **< 0.5 s (`Praat C++` + pure NumPy/SciPy DSP — zero `librosa`/`numba`)** |
| Language support | Kannada-focused local Whisper | **99+ languages (`auto`) + English translation + RTL** |
| Render Free (512 MB RAM) deploy | OOM / build failure (PyTorch/Whisper) | **Live & lean (`requirements.txt` split + Groq Whisper)** |
| PDF & data exports | Disk-leaking ReportLab PDF | **In-memory PDF + Unicode Print PDF + JSON/CSV/TXT/SRT/VTT** |
| Security & QA | No rate limit, no CI, no tests | **Rate limiter, security headers, `X-Request-ID`, Docker, CI, 7 tests** |

---

## 📂 Project Layout

```text
├── src/
│   ├── api.py                 # FastAPI v3 server (rate limit, security headers, tracing, routes)
│   ├── preprocess.py          # soundfile fast path + librosa / FFmpeg mono 16 kHz normalizer
│   ├── feature_extraction.py  # 86 features, Praat C++ F0, contours & signal quality gate
│   ├── classification.py      # RF + XGBoost (lazy) + SVM ensemble & transparent heuristics
│   ├── explainability.py      # Composite Voice Index, reference checks & SHAP / RF drivers
│   ├── transcription.py       # Groq Whisper (99+ langs + English translate) & local fallback
│   ├── diarization.py         # Optional local pyannote.audio speaker diarization
│   ├── report.py              # In-memory Warm Editorial ReportLab PDF generator
│   ├── augment.py             # Non-compounding audio dataset augmentation
│   └── pipeline.py            # CLI inference & speaker-grouped CV training
├── frontend/
│   ├── vercel.json            # Vercel SPA rewrite configuration
│   └── src/
│       ├── lib/               # API client (api.js) & localStorage history (storage.js)
│       ├── components/        # Header, AudioInput, DiagnosticHeader, AcousticCharts,
│       │                      # ClinicalChecks, ShapDrivers, TranscriptPanel, FeatureExplorer,
│       │                      # CatalogueView, CompareView, HistoryView, ErrorBoundary
│       ├── App.jsx            # Main application shell & print orchestration
│       └── index.css          # Warm Editorial Light tokens + @media print stylesheet
├── tests/
│   └── test_backend.py        # 7 automated backend, DSP, security & API tests
├── docs/
│   └── acoustic_parameters.md # Reference notes on vocal features
├── .github/workflows/ci.yml   # GitHub Actions CI (Python 3.11 + Node 22)
├── Dockerfile & .dockerignore # Production container image
├── render.yaml                # 1-click Render Blueprint
├── requirements.txt           # Lean production dependencies (Render Free ready)
├── requirements-ml.txt        # Optional local ML / Whisper / pyannote extras
└── sample.wav                 # Built-in 30s demo recording
```

---

## 📋 Comprehensive API Reference

All endpoints are served from `https://speaksense-api-5zug.onrender.com`:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | API metadata, version (`3.2.0`), and live capabilities |
| `GET` | `/health` | Liveness probe, feature count (`86`), capabilities, and limits |
| `GET` | `/ready` | Readiness probe verifying pre-warmed ML models & optional Redis |
| `GET` | `/metrics` | Prometheus `0.0.4` metrics *(optional `SPEAKSENSE_METRICS_TOKEN`)* |
| `GET` | `/models/metrics` | Speaker-disjoint CV metrics, confusion matrices & dataset caveats |
| `GET` | `/languages` | Default (`auto`), `accepts_any_iso2`, and 34 curated languages |
| `GET` | `/features/catalogue` | Full 9-family acoustic parameter taxonomy with units & clinical notes |
| `GET` | `/demo/sample` | Serves the bundled 30s demo recording (`sample.wav`) |
| `POST` | `/analyze` | Normalizes audio; returns 86 features, contours, quality gate, index & extended screening (`SHA-256` cached) |
| `POST` | `/v2/jobs/analyze` | Async analysis job (`202 Accepted`) backed by Redis workers or local pool |
| `GET` | `/v2/jobs/{job_id}` | Poll status/result of an async analysis job |
| `GET/POST/DELETE` | `/v2/screenings` | Optional multi-tenant anonymized summaries (`DATABASE_URL` + `SPEAKSENSE_API_KEYS`) |
| `POST` | `/transcribe?language=auto` | Transcribes speech in any of 99+ Whisper languages (`auto` or ISO 639-1) |
| `POST` | `/transcribe/diarized?language=auto` | Speaker-diarized transcription when `pyannote` is installed, else single-speaker |
| `POST` | `/translate` | Translates speech from any spoken language directly into English (Groq Whisper) |
| `POST` | `/report` | Streams an in-memory Clinical Acoustics diagnostic PDF (`application/pdf`) |
| `GET` | `/train/info` | Model artifact presence & whether training endpoints are enabled |
| `GET` | `/train/status` | Background training job status |
| `POST` | `/train/run` | Trigger local training pipeline *(gated: `403` unless `SPEAKSENSE_ENABLE_TRAINING=true`)* |

See [`docs/SCALING.md`](docs/SCALING.md) for horizontal scaling with Docker Compose (`--scale worker=4`), Redis, Postgres, Cloud Run, and Fly.io.

---

<div align="center">
  <i>SpeakSense v3.0 · Language-Agnostic Clinical Speech Diagnostic & Acoustic Telemetry Engine · Built by <a href="https://github.com/suryakrishna17">Surya Krishna</a>.</i>
</div>
