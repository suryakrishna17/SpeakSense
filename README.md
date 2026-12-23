# SpeakSense

**Language-Agnostic Clinical Speech Diagnostic & Acoustic Telemetry Engine**

SpeakSense is an AI-assisted speech screening platform combining **86 language-agnostic acoustic features** (Praat C++ autocorrelation & Librosa), automatic **recording quality gating** (SNR, clipping, duration, voicing), a **Composite Voice Screening Index**, interactive **$F_0$ pitch and energy contours**, **99+ language transcription & English translation** (via Groq Whisper API or local `faster-whisper`), **Unicode-safe printable PDF & streaming ReportLab PDFs**, **SRT/VTT/TXT/JSON/CSV exports**, and side-by-side **session comparison**.

> **Screening notice:** SpeakSense is an assistive acoustic screening tool, not a medical diagnosis device. Findings should be reviewed by a qualified speech-language pathologist.

---

## Key Capabilities

- **Warm Editorial Clinical UI** (`React 19` + `Vite 8` + `Recharts`): calm, high-contrast medical-grade interface with `Newsreader` display typography, `DM Sans` UI copy, and `JetBrains Mono` tabular telemetry.
- **Live Acoustic Telemetry**: Interactive waveform envelope, fundamental frequency ($F_0$) pitch contour with normative band shading, relative energy curve (dBFS), 6-axis balance radar, and 13-band MFCC timbre chart.
- **86-Parameter Extraction**: MFCCs (39), Pitch/F0 incl. median & IQR (7), Jitter (3), Shimmer in true **dB** + APQ% (3), HNR (1), Spectral (13), Formants F1–F3 + F1/F2 dispersion (5), Energy & Signal Quality (6), and universal Temporal/Prosodic incl. syllable & articulation rate (9).
- **Signal Quality Gate & Composite Index**: Automatic SNR/clipping/duration grading warns before interpreting sensitive perturbation metrics; transparent 0–100 composite index breaks down Stability, Clarity, Fluency, Resonance, and Projection.
- **Universal Languages (99+ Whisper languages)**: Auto-detect default, 34 curated global & South Asian languages, arbitrary ISO 639-1 codes, **Translate to English** (`/translate`), automatic RTL (`dir="auto"`) rendering, and **TXT / SRT / VTT** exports.
- **Production Security & Reliability**: Sliding-window per-IP rate limiting, security headers (`nosniff`, `DENY`, `Referrer-Policy`, `Permissions-Policy`), `X-Request-ID` tracing, `Dockerfile`, GitHub Actions CI, React `ErrorBoundary`, and Unicode-native Print-to-PDF.
- **One-Click Demo & Live Recording**: Test instantly with the bundled sample audio or record directly from the microphone (properly normalized via FFmpeg regardless of WebM/Opus/M4A/WAV codec).
- **Dual-Engine Transcription**: Zero-RAM **Groq Whisper API** (`whisper-large-v3-turbo`) for cloud deploys on Render Free, with automatic fallback to local `faster-whisper` and optional `pyannote.audio` diarization.
- **In-Memory PDF Reports**: Clean ReportLab PDFs streamed directly from memory (zero disk writes or temp leaks on stateless hosts).
- **Compare & History**: Save analyses locally in your browser and compare any two recordings side by side with parameter deltas and overlaid radar plots.

---

## Project Layout

```text
SpeakSense/
├── src/
│   ├── api.py                 # FastAPI v2 backend (Render-tuned, sync DSP workers)
│   ├── preprocess.py          # Mono 16 kHz PCM-16 WAV normalization + FFmpeg fallback
│   ├── feature_extraction.py  # 75-feature extractor + contour downsampler
│   ├── classification.py      # RF + XGBoost + SVM ensemble + transparent heuristics
│   ├── explainability.py      # SHAP / RF importance + clinical threshold checks
│   ├── transcription.py       # Groq Whisper API + optional local faster-whisper
│   ├── diarization.py         # Optional local pyannote.audio diarization
│   ├── report.py              # In-memory Warm Editorial PDF generator
│   ├── augment.py             # Non-compounding audio augmentation helper
│   └── pipeline.py            # CLI inference & speaker-grouped CV training
├── frontend/                  # React 19 + Vite 8 web app (Vercel)
│   ├── vercel.json
│   └── src/
│       ├── lib/               # API client & localStorage history helpers
│       └── components/        # Modular clinical UI components
├── tests/
│   └── test_backend.py        # Focused backend & API verification tests
├── render.yaml                # Render Blueprint for backend deploy
├── requirements.txt           # Lean production deps (fits Render Free 512 MB RAM)
├── requirements-ml.txt        # Optional heavy local ML/ASR/diarization deps
└── sample.wav                 # Built-in demo recording
```

---

## Local Development

### 1. Backend
```bash
pip install -r requirements.txt
# Optional for local Kannada transcription & training:
# pip install -r requirements-ml.txt

uvicorn src.api:app --reload --port 8000
```
Open interactive docs at `http://localhost:8000/docs`.

### 2. Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

### 3. Tests
```bash
python tests/test_backend.py
```

---

## Live Deployment (Render + Vercel)

### Backend → Render (Free Tier)
1. Push this repository to GitHub.
2. In [Render](https://render.com), click **New → Blueprint** and select this repo (`render.yaml` auto-configures Python `3.11.11`, lean `requirements.txt`, health check `/health`, and Uvicorn).
3. Set environment variables in Render:
   - `SPEAKSENSE_CORS_ORIGINS`: your Vercel production URL (e.g. `https://speaksense.vercel.app`)
   - `GROQ_API_KEY` *(optional, recommended)*: free key from [console.groq.com/keys](https://console.groq.com/keys) to enable fast Kannada/English Whisper transcription with zero RAM overhead.
4. Deploy and note your live API URL (e.g. `https://speaksense-api.onrender.com`).

### Frontend → Vercel
1. In [Vercel](https://vercel.com), click **Add New → Project** and import this repo.
2. Set **Root Directory** to `frontend`.
3. Add environment variable:
   - `VITE_API_URL`: your Render API URL (no trailing slash, e.g. `https://speaksense-api.onrender.com`)
4. Deploy!

---

## What Changed in v2
- Fixed Praat shimmer calculation (`Get shimmer (local, dB)` instead of ratio) so the `0.35 dB` clinical cutoff is acoustically accurate.
- Normalized all uploaded & live-recorded browser audio (`.webm`/`.mp3`/`.m4a`/`.ogg`) to 16 kHz mono PCM-16 WAV before Praat/Librosa extraction.
- Fixed `/analyze` to run CPU-heavy DSP in worker threads and return **all 75 acoustic features** plus downsampled pitch/energy/waveform contours.
- Replaced disk-leaking PDF generation with sanitized, in-memory streaming PDFs.
- Added speaker-grouped CV (`StratifiedGroupKFold`) and non-compounding augmentation.
- Split lean production dependencies (`requirements.txt`) from heavy local ML/ASR deps (`requirements-ml.txt`) and added Groq Whisper API support so transcription works smoothly on Render Free.
- Complete UI revamp in a calm **Warm Editorial Light** clinical aesthetic with instant demo sample, live pitch contours, searchable feature explorer, parameter catalogue, and side-by-side comparison.
