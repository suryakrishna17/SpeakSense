"""Clinical Acoustics PDF diagnostic report generator (in-memory, zero disk leaks)."""

from __future__ import annotations

import io
import re
from datetime import datetime, timezone
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Clinical Acoustics & Harmonic Glass palette (mirrors frontend design system)
C_BG_WARM = colors.HexColor("#EEF3F5")
C_INK = colors.HexColor("#0F172A")
C_INK_DIM = colors.HexColor("#334155")
C_MUTED = colors.HexColor("#526171")
C_RULE = colors.HexColor("#CBD5E1")
C_COBALT = colors.HexColor("#0F766E")
C_EMERALD = colors.HexColor("#047857")
C_CRIMSON = colors.HexColor("#BE123C")
C_OCHRE = colors.HexColor("#B45309")
C_WHITE = colors.white


def sanitize_filename(name: str) -> str:
    """Strip path separators and unsafe characters for Content-Disposition."""
    # Take basename across both POSIX and Windows separators first
    leaf = (name or "analysis").replace("\\", "/").split("/")[-1]
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", leaf.strip()).strip("._") or "analysis"
    if "." in base:
        base = base.rsplit(".", 1)[0]
    return base[:64] or "analysis"


def _styles() -> dict[str, ParagraphStyle]:
    return {
        "eyebrow": ParagraphStyle(
            "eyebrow",
            fontSize=8,
            fontName="Helvetica-Bold",
            textColor=C_COBALT,
            spaceAfter=2,
            letterSpacing=1.2,
        ),
        "title": ParagraphStyle(
            "title",
            fontSize=24,
            fontName="Times-Bold",
            textColor=C_INK,
            spaceAfter=4,
            alignment=TA_LEFT,
        ),
        "subtitle": ParagraphStyle(
            "subtitle",
            fontSize=10,
            fontName="Helvetica",
            textColor=C_MUTED,
            spaceAfter=10,
        ),
        "section": ParagraphStyle(
            "section",
            fontSize=12.5,
            fontName="Times-Bold",
            textColor=C_INK,
            spaceBefore=14,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "body",
            fontSize=9.5,
            fontName="Helvetica",
            textColor=C_INK_DIM,
            spaceAfter=6,
            leading=14,
        ),
        "small": ParagraphStyle(
            "small",
            fontSize=8,
            fontName="Helvetica",
            textColor=C_MUTED,
            alignment=TA_CENTER,
        ),
        "disclaimer": ParagraphStyle(
            "disclaimer",
            fontSize=7.5,
            fontName="Helvetica-Oblique",
            textColor=C_MUTED,
            leading=10.5,
        ),
        "badge_label": ParagraphStyle(
            "badge_label",
            fontSize=7.5,
            fontName="Helvetica-Bold",
            textColor=C_MUTED,
            alignment=TA_CENTER,
        ),
        "badge_ok": ParagraphStyle(
            "badge_ok",
            fontSize=11,
            fontName="Helvetica-Bold",
            textColor=C_EMERALD,
            alignment=TA_CENTER,
        ),
        "badge_flag": ParagraphStyle(
            "badge_flag",
            fontSize=11,
            fontName="Helvetica-Bold",
            textColor=C_CRIMSON,
            alignment=TA_CENTER,
        ),
        "badge_neutral": ParagraphStyle(
            "badge_neutral",
            fontSize=11,
            fontName="Helvetica-Bold",
            textColor=C_INK,
            alignment=TA_CENTER,
        ),
        "mono": ParagraphStyle(
            "mono",
            fontSize=8.5,
            fontName="Courier",
            textColor=C_COBALT,
            spaceAfter=2,
            leading=12,
        ),
    }


def _status_color(status: str):
    return {
        "normal": C_EMERALD,
        "above_normal": C_CRIMSON,
        "below_normal": C_OCHRE,
    }.get(status, C_MUTED)


def _is_latin_safe(text: str) -> bool:
    """ReportLab base PDF fonts support Latin-1; detect non-Latin scripts (e.g. Kannada)."""
    return all(ord(ch) < 256 for ch in text)


def generate_report_bytes(
    features: dict,
    classification: dict,
    explanation: dict,
    transcript_segments: list[dict] | None = None,
    audio_filename: str = "sample.wav",
    total_features: int = 86,
) -> tuple[bytes, str]:
    """Build a polished diagnostic PDF entirely in memory.

    Returns (pdf_bytes, download_filename).
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"SpeakSense Report - {audio_filename}",
    )

    S = _styles()
    story = []
    W = A4[0] - 36 * mm
    now = datetime.now(timezone.utc).strftime("%B %d, %Y  %H:%M UTC")
    mode = classification.get("mode", "clinical_heuristic")
    mode_label = "Ensemble ML (RF + HGB + SVM)" if mode == "ensemble_ml" else "Clinical Threshold Heuristic"

    # Header
    story.append(Paragraph("ACOUSTIC SCREENING REPORT", S["eyebrow"]))
    story.append(Paragraph("SpeakSense", S["title"]))
    story.append(Paragraph("Clinical Speech Diagnostic & Acoustic Telemetry Engine", S["subtitle"]))
    story.append(HRFlowable(width="100%", thickness=1.2, color=C_INK, spaceAfter=10))

    meta = Table(
        [
            ["Recording", escape(audio_filename[:44]), "Generated", now],
            ["Parameters", str(total_features), "Inference Mode", mode_label],
        ],
        colWidths=[28 * mm, 64 * mm, 30 * mm, 52 * mm],
    )
    meta.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 0), (0, -1), C_MUTED),
        ("TEXTCOLOR", (2, 0), (2, -1), C_MUTED),
        ("TEXTCOLOR", (1, 0), (1, -1), C_INK),
        ("TEXTCOLOR", (3, 0), (3, -1), C_INK),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(meta)
    story.append(Spacer(1, 10))

    # 1. Classification Summary
    story.append(Paragraph("1. Screening Classification", S["section"]))
    age_r = classification.get("age", {})
    gen_r = classification.get("gender", {})
    typ_r = classification.get("typicality", {})

    def _conf(r: dict) -> str:
        c = float(r.get("confidence", 0) or 0)
        return f"{c * 100:.0f}% confidence" if c > 0 else "N/A"

    typ_pred = str(typ_r.get("prediction", "unknown")).lower()
    typ_style = S["badge_ok"] if typ_pred == "typical" else (S["badge_flag"] if typ_pred == "atypical" else S["badge_neutral"])

    badge_tbl = Table(
        [
            [
                Paragraph("AGE GROUP", S["badge_label"]),
                Paragraph("PITCH PROFILE", S["badge_label"]),
                Paragraph("SPEECH QUALITY", S["badge_label"]),
            ],
            [
                Paragraph(escape(str(age_r.get("prediction", "unknown")).upper()), S["badge_neutral"]),
                Paragraph(escape(str(gen_r.get("prediction", "unknown")).upper()), S["badge_neutral"]),
                Paragraph(escape(typ_pred.upper()), typ_style),
            ],
            [
                Paragraph(_conf(age_r), S["small"]),
                Paragraph(_conf(gen_r), S["small"]),
                Paragraph(_conf(typ_r), S["small"]),
            ],
        ],
        colWidths=[W / 3] * 3,
    )
    badge_tbl.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.75, C_RULE),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, C_RULE),
        ("BACKGROUND", (0, 0), (-1, 0), C_BG_WARM),
        ("BACKGROUND", (0, 1), (-1, 2), C_WHITE),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(KeepTogether([badge_tbl]))
    story.append(Spacer(1, 8))

    clinical = explanation.get("clinical", {})
    if clinical.get("narrative"):
        story.append(Paragraph(escape(clinical["narrative"]), S["body"]))

    # 2. Clinical Reference Checks
    checks = clinical.get("clinical_checks", [])
    if checks:
        story.append(Paragraph("2. Clinical Reference Comparison", S["section"]))
        rows = [["Parameter", "Measured", "Reference Band", "Status"]]
        status_map = {
            "normal": "Within Range",
            "above_normal": "Elevated",
            "below_normal": "Reduced",
            "unmeasured": "Unmeasured",
        }
        for c in checks:
            unit = c.get("unit", "")
            val = c.get("value", 0)
            val_str = f"{val:.3f} {unit}".strip() if isinstance(val, (int, float)) else str(val)
            rows.append([
                escape(str(c.get("parameter", ""))),
                val_str,
                escape(str(c.get("normal_range", ""))),
                status_map.get(c.get("status", ""), escape(str(c.get("status", "")))),
            ])
        tbl = Table(rows, colWidths=[64 * mm, 32 * mm, 44 * mm, 34 * mm])
        ts = [
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("BACKGROUND", (0, 0), (-1, 0), C_INK),
            ("TEXTCOLOR", (0, 0), (-1, 0), C_WHITE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [C_WHITE, C_BG_WARM]),
            ("GRID", (0, 0), (-1, -1), 0.4, C_RULE),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]
        for idx, c in enumerate(checks, start=1):
            ts.append(("TEXTCOLOR", (3, idx), (3, idx), _status_color(c.get("status", ""))))
            ts.append(("FONTNAME", (3, idx), (3, idx), "Helvetica-Bold"))
        tbl.setStyle(TableStyle(ts))
        story.append(tbl)

    # 3. Key Acoustic Metrics
    story.append(Paragraph("3. Key Acoustic Measurements", S["section"]))
    key_display = [
        ("f0_mean_hz", "Fundamental Frequency (F0 Mean)", "Hz"),
        ("f0_std_hz", "Pitch Variability (F0 Std)", "Hz"),
        ("jitter_local_pct", "Jitter (Local)", "%"),
        ("shimmer_local_db", "Shimmer (Local)", "dB"),
        ("hnr_mean_db", "Harmonics-to-Noise Ratio (HNR)", "dB"),
        ("voiced_fraction", "Voiced Speech Fraction", ""),
        ("pause_count", "Pause Count", ""),
        ("speech_rate_approx", "Pause Rate", "pauses/s"),
        ("f1_mean_hz", "Formant F1 Mean", "Hz"),
        ("f2_mean_hz", "Formant F2 Mean", "Hz"),
        ("spectral_centroid_mean", "Spectral Centroid Mean", "Hz"),
        ("total_duration_sec", "Analyzed Duration", "s"),
    ]
    feat_rows = [["Feature", "Value", "Unit"]]
    for k, lbl, unit in key_display:
        v = features.get(k)
        if v is None:
            continue
        v_str = f"{v:.4f}" if isinstance(v, float) else str(v)
        feat_rows.append([lbl, v_str, unit])

    ft = Table(feat_rows, colWidths=[96 * mm, 42 * mm, 36 * mm])
    ft.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("BACKGROUND", (0, 0), (-1, 0), C_COBALT),
        ("TEXTCOLOR", (0, 0), (-1, 0), C_WHITE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [C_WHITE, C_BG_WARM]),
        ("GRID", (0, 0), (-1, -1), 0.4, C_RULE),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(ft)

    # 4. Model drivers (when ML models are active)
    for task_key, task_title in [
        ("typicality_explanation", "Typical vs Atypical"),
        ("age_explanation", "Adult vs Child"),
    ]:
        top = (explanation.get(task_key) or {}).get("top_features") or []
        if not top:
            continue
        story.append(Paragraph(f"4. Model Drivers — {task_title}", S["section"]))
        d_rows = [["Feature", "Magnitude", "Direction"]]
        for item in top[:6]:
            d_rows.append([
                escape(str(item.get("label", item.get("feature", "")))),
                f"{abs(float(item.get('shap_value', 0))):.5f}",
                escape(str(item.get("direction", ""))),
            ])
        dt = Table(d_rows, colWidths=[96 * mm, 36 * mm, 42 * mm])
        dt.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("BACKGROUND", (0, 0), (-1, 0), C_INK),
            ("TEXTCOLOR", (0, 0), (-1, 0), C_WHITE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [C_WHITE, C_BG_WARM]),
            ("GRID", (0, 0), (-1, -1), 0.4, C_RULE),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(dt)

    # 5. Transcript (optional)
    if transcript_segments:
        story.append(Paragraph("5. Speech Transcript", S["section"]))
        non_latin_noted = False
        for seg in transcript_segments[:30]:
            text = (seg.get("transcription") or "").strip()
            if not text:
                continue
            spk = escape(str(seg.get("speaker", "speaker-1")))
            start = float(seg.get("start", 0) or 0)
            end = float(seg.get("end", 0) or 0)
            story.append(Paragraph(f"[{spk}]  {start:05.2f}s -> {end:05.2f}s", S["mono"]))
            if _is_latin_safe(text):
                story.append(Paragraph(escape(text), S["body"]))
            elif not non_latin_noted:
                story.append(Paragraph(
                    "(Non-Latin script transcript omitted in standard PDF font; export TXT/JSON from the web dashboard for full Unicode text.)",
                    S["disclaimer"],
                ))
                non_latin_noted = True

    # Footer disclaimer
    story.append(Spacer(1, 12))
    story.append(HRFlowable(width="100%", thickness=0.6, color=C_RULE, spaceAfter=6))
    disclaimer = clinical.get(
        "disclaimer",
        "SpeakSense is an AI-assisted acoustic screening tool, not a medical diagnosis.",
    )
    story.append(Paragraph(escape(disclaimer), S["disclaimer"]))
    story.append(Paragraph(f"SpeakSense v3.0  |  Generated {now}", S["disclaimer"]))

    doc.build(story)
    pdf_bytes = buf.getvalue()
    buf.close()
    download_name = f"SpeakSense_{sanitize_filename(audio_filename)}_report.pdf"
    return pdf_bytes, download_name
