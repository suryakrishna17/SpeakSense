"""Optional Postgres summary store for multi-tenant clinic / SaaS deployments.

Privacy-by-design invariants:
  - Stores ONLY anonymized acoustic summaries and model verdicts (NEVER raw audio).
  - Active only when DATABASE_URL is set and `psycopg` is installed (requirements-scale.txt).
  - Every row is scoped to `tenant_id` derived from SHA-256(API key) so tenants are isolated.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import uuid

log = logging.getLogger("speaksense.store")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS screenings (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    model_version TEXT NOT NULL,
    model_mode TEXT NOT NULL,
    age_prediction TEXT,
    gender_prediction TEXT,
    typicality_prediction TEXT,
    quality_grade TEXT,
    vqi_overall INTEGER,
    key_features JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_screenings_tenant_created
    ON screenings (tenant_id, created_at DESC);
"""


def parse_api_keys(raw: str | None = None) -> list[str]:
    source = raw if raw is not None else os.environ.get("SPEAKSENSE_API_KEYS", "")
    return [k.strip() for k in source.split(",") if k.strip()]


def authenticate_tenant(provided_key: str | None, allowed_keys: list[str]) -> str | None:
    """Validate API key in constant time and return stable non-reversible tenant_id."""
    if not provided_key or not allowed_keys:
        return None
    candidate = provided_key.strip()
    matched = False
    for key in allowed_keys:
        if hmac.compare_digest(candidate, key):
            matched = True
    if not matched:
        return None
    return hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:16]


class ScreeningStore:
    """Thin optional Postgres repository for screening summaries."""

    def __init__(self, database_url: str | None = None) -> None:
        self._url = (database_url if database_url is not None else os.environ.get("DATABASE_URL", "")).strip()
        self._psycopg = None
        self._enabled = False
        if not self._url:
            return
        try:
            import psycopg  # optional dependency in requirements-scale.txt

            self._psycopg = psycopg
            with psycopg.connect(self._url, connect_timeout=3) as conn:
                with conn.cursor() as cur:
                    cur.execute(_SCHEMA_SQL)
                conn.commit()
            self._enabled = True
            log.info("Connected to Postgres screening summary store.")
        except Exception as exc:
            log.warning("Postgres store unavailable (%s) — /v2/screenings disabled.", exc)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def save_summary(self, tenant_id: str, result: dict) -> str:
        if not self._enabled or self._psycopg is None:
            raise RuntimeError("Screening store is not enabled.")
        screening_id = uuid.uuid4().hex[:16]
        cls = result.get("classification") or {}
        rq = result.get("recording_quality") or {}
        vqi = result.get("voice_quality_index") or {}
        with self._psycopg.connect(self._url, connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO screenings (
                        id, tenant_id, filename, model_version, model_mode,
                        age_prediction, gender_prediction, typicality_prediction,
                        quality_grade, vqi_overall, key_features
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                    """,
                    (
                        screening_id,
                        tenant_id,
                        str(result.get("filename") or "recording.wav")[:120],
                        str(result.get("version") or "3.0.0")[:32],
                        str(result.get("model_mode") or "clinical_heuristic")[:32],
                        str((cls.get("age") or {}).get("prediction") or "unknown")[:32],
                        str((cls.get("gender") or {}).get("prediction") or "unknown")[:32],
                        str((cls.get("typicality") or {}).get("prediction") or "unknown")[:32],
                        str(rq.get("grade") or "unknown")[:16],
                        int(vqi.get("overall") or 0),
                        json.dumps(result.get("key_features") or {}),
                    ),
                )
            conn.commit()
        return screening_id

    def list_summaries(self, tenant_id: str, limit: int = 50) -> list[dict]:
        if not self._enabled or self._psycopg is None:
            raise RuntimeError("Screening store is not enabled.")
        capped = max(1, min(100, int(limit)))
        with self._psycopg.connect(self._url, connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, filename, model_version, model_mode,
                           age_prediction, gender_prediction, typicality_prediction,
                           quality_grade, vqi_overall, key_features, created_at
                    FROM screenings
                    WHERE tenant_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (tenant_id, capped),
                )
                rows = cur.fetchall()
        return [
            {
                "id": r[0],
                "filename": r[1],
                "model_version": r[2],
                "model_mode": r[3],
                "age": r[4],
                "gender": r[5],
                "typicality": r[6],
                "quality_grade": r[7],
                "vqi_overall": r[8],
                "key_features": r[9],
                "created_at": r[10].isoformat() if r[10] else None,
            }
            for r in rows
        ]

    def delete_summary(self, tenant_id: str, screening_id: str) -> bool:
        if not self._enabled or self._psycopg is None:
            raise RuntimeError("Screening store is not enabled.")
        with self._psycopg.connect(self._url, connect_timeout=3) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM screenings WHERE id = %s AND tenant_id = %s",
                    (screening_id, tenant_id),
                )
                deleted = cur.rowcount > 0
            conn.commit()
        return deleted
