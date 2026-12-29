# SpeakSense Scaling Guide

SpeakSense runs cleanly on **Render Free (512 MB RAM, 1 worker)** with zero external dependencies, and scales horizontally to thousands of concurrent users simply by enabling environment variables and `requirements-scale.txt`.

## Architecture Overview

```mermaid
flowchart LR
    U["Browser / Client"] --> V["Vercel CDN (React SPA)"]
    V --> API["FastAPI API (N replicas)"]
    API --> RL["Redis Sliding-Window RL & SHA-256 Cache"]
    API --> Q["Redis Job Queue (POST /v2/jobs/analyze)"]
    Q --> W["DSP Workers (python -m src.worker × M)"]
    API --> G["Groq Whisper API (global cap + semaphore)"]
    API --> PG["Postgres (optional anonymized summaries)"]
    API --> M["GET /metrics (Prometheus 0.0.4)"]
```

## Stage 1 — Single-Instance Burst Safety (Enabled by Default)

Works on Render Free with zero extra services:

- **Model pre-warming:** Loads all 3 `.pkl` ensembles (~991 KB total) during startup (`lifespan`) so the first request has zero model-load lag.
- **Load shedding (`503 Retry-After`):** Bounded semaphores (`SPEAKSENSE_MAX_CONCURRENT_ANALYZE=2`, `SPEAKSENSE_MAX_CONCURRENT_GROQ=4`) prevent OOM crashes under traffic spikes; the frontend automatically retries once on `503`.
- **Content-hash (`SHA-256`) LRU cache:** Identical recordings (e.g., demo clips) return immediately with `X-Cache: HIT` without acquiring a DSP slot.
- **Global Groq budget guard:** `SPEAKSENSE_RATE_LIMIT_GROQ_GLOBAL_PER_MIN=60` caps total upstream spend across all IPs combined.
- **Health vs. readiness probes:** `/health` (liveness) and `/ready` (checks loaded ML models + optional Redis ping).
- **Observability:** `GET /metrics` exposes Prometheus 0.0.4 counters and stage latencies (`analysis_norm_ms`, `analysis_feat_ms`, `analysis_cls_ms`, `shed_503_total`, `cache_hits_total`). Protect it in production with `SPEAKSENSE_METRICS_TOKEN`.

## Stage 2 — Horizontal Multi-Instance Scale (Docker Compose / Cloud Run / Fly.io)

### Option A: Docker Compose (`api` + scalable `worker` + `redis` + `postgres`)

```bash
cp .env.example .env
# Set POSTGRES_PASSWORD, SPEAKSENSE_CORS_ORIGINS, GROQ_API_KEY, SPEAKSENSE_API_KEYS
docker compose up --build --scale worker=4
```

- Web API returns `202 Accepted` on `POST /v2/jobs/analyze` and clients poll `GET /v2/jobs/{job_id}`.
- Each `worker` pins BLAS/OpenMP/loky threads to `1`, so scaling horizontally by replicas gives linear CPU throughput for Praat C++ and SciPy DSP.
- Audio payloads are stored in Redis with a short TTL (`<= 300s`) and deleted immediately on completion or failure. Temporary files live in RAM-backed `tmpfs`.

### Option B: Google Cloud Run

```bash
gcloud run deploy speaksense-api \
  --source . \
  --region asia-south1 \
  --memory 1Gi --cpu 1 \
  --min-instances 1 --max-instances 10 \
  --concurrency 8 \
  --set-env-vars "SPEAKSENSE_CORS_ORIGINS=https://speak-sense-eight.vercel.app,SPEAKSENSE_JSON_LOGS=true,SPEAKSENSE_MAX_CONCURRENT_ANALYZE=2"
```

Attach **Upstash Redis** (`REDIS_URL`) for shared rate limits, shared cache hits, and distributed async jobs across Cloud Run instances.

### Option C: Fly.io

A ready-to-use [fly.toml](../fly.toml) is included:

```bash
fly launch --copy-config --no-deploy
fly secrets set SPEAKSENSE_CORS_ORIGINS=https://speak-sense-eight.vercel.app GROQ_API_KEY=... REDIS_URL=...
fly deploy
```

## Stage 3 — Multi-Tenant Summaries & Observability

Set `DATABASE_URL` (e.g., Supabase/Neon/Postgres) + `SPEAKSENSE_API_KEYS` (comma-separated secrets) with `requirements-scale.txt` installed to enable:

- `GET /v2/screenings` — list tenant-scoped anonymized summaries
- `POST /v2/screenings` — persist anonymized screening verdict & numeric KPIs
- `DELETE /v2/screenings/{id}` — delete a tenant's summary

**Privacy invariants:**
- **Zero raw audio persistence:** Only numeric features and model verdicts are ever stored in Postgres.
- **Tenant isolation:** `tenant_id` is derived from `SHA-256(api_key)` and compared in constant time (`hmac.compare_digest`).
- **Clinical compliance note:** For regulated clinical use (HIPAA/GDPR/DPDP), add signed BAAs/DPAs with your hosting, Redis, Postgres, and ASR providers, enforce TLS-only transit, and pin region residency.

## Key Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `REDIS_URL` | *(empty)* | Enables distributed RL, shared cache, and Redis worker queue |
| `DATABASE_URL` | *(empty)* | Enables optional Postgres anonymized summary store (`/v2/screenings`) |
| `SPEAKSENSE_API_KEYS` | *(empty)* | Comma-separated API keys protecting `/v2/screenings` |
| `SPEAKSENSE_MAX_CONCURRENT_ANALYZE` | `2` | Per-worker DSP concurrency cap before returning `503 Retry-After` |
| `SPEAKSENSE_MAX_CONCURRENT_GROQ` | `4` | Per-worker upstream ASR concurrency cap |
| `SPEAKSENSE_RATE_LIMIT_GROQ_GLOBAL_PER_MIN` | `60` | Global Groq spend guard across all client IPs |
| `SPEAKSENSE_CACHE_TTL_SEC` | `3600` | `SHA-256` analysis cache TTL (`0` disables) |
| `SPEAKSENSE_JOB_TTL_SEC` | `900` | Async job result retention before auto-expiry |
| `SPEAKSENSE_METRICS_TOKEN` | *(empty)* | Optional bearer/header token protecting `GET /metrics` |
| `SPEAKSENSE_JSON_LOGS` | `false` | Emit structured JSON logs for Cloud Run / Loki / Datadog |
| `WEB_CONCURRENCY` | `1` | Number of Uvicorn worker processes inside container |
