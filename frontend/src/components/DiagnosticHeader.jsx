import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileJson,
  HelpCircle,
  Loader2,
  Printer,
  ShieldCheck,
} from "lucide-react";
import ExtendedScreening from "./ExtendedScreening";

function pct(val) {
  const n = Number(val);
  return Number.isFinite(n) && n > 0 ? Math.round(n * 100) : 0;
}

const SUB_LABELS = {
  stability: "Stability",
  clarity: "Clarity",
  fluency: "Fluency",
  resonance: "Resonance",
  projection: "Projection",
};

export default function DiagnosticHeader({
  result,
  onDownloadPdf,
  onPrintReport,
  onDownloadJson,
  exporting,
}) {
  const cls = result.classification || {};
  const kf = result.key_features || {};
  const rq = result.recording_quality || null;
  const vqi = result.voice_quality_index || null;
  const typPred = cls.typicality?.prediction || "unknown";
  const isML = result.model_mode === "ensemble_ml";

  const verdictConfig = {
    typical: {
      icon: CheckCircle2,
      color: "var(--emerald)",
      title: "Typical Voice Profile",
      subtitle: "Perturbation & clarity metrics sit within normative screening bands.",
    },
    atypical: {
      icon: AlertTriangle,
      color: "var(--crimson)",
      title: "Atypical Acoustic Markers Flagged",
      subtitle: "One or more perturbation indicators fall outside clinical reference ranges.",
    },
    unknown: {
      icon: HelpCircle,
      color: "var(--ochre)",
      title: "Insufficient Voiced Speech",
      subtitle: "Upload a clearer clip with at least 2–3 seconds of sustained speech.",
    },
  }[typPred] || {
    icon: HelpCircle,
    color: "var(--ink-muted)",
    title: "Screening Complete",
    subtitle: "",
  };

  const VerdictIcon = verdictConfig.icon;
  const f0Display = kf.f0_median_hz || kf.f0_mean_hz;

  const cards = [
    {
      label: "Age Group",
      value: cls.age?.prediction || "unknown",
      confidence: pct(cls.age?.confidence),
      barColor: "#0f766e",
    },
    {
      label: "Pitch Profile",
      value: cls.gender?.prediction || "unknown",
      confidence: pct(cls.gender?.confidence),
      barColor: "#434b56",
    },
    {
      label: "Voice Screening",
      value: typPred,
      confidence: pct(cls.typicality?.confidence),
      barColor: typPred === "typical" ? "#047857" : typPred === "atypical" ? "#b91c1c" : "#b45309",
    },
  ];

  const tiles = [
    { label: "Median F0", value: f0Display ? f0Display.toFixed(1) : "—", unit: "Hz", ref: "85–255 adult" },
    { label: "Clarity (HNR)", value: kf.hnr_mean_db?.toFixed(1) ?? "—", unit: "dB", ref: "Normal ≥ 20" },
    { label: "Jitter", value: kf.jitter_local_pct?.toFixed(2) ?? "—", unit: "%", ref: "Ref ≤ 1.04%" },
    { label: "Shimmer", value: kf.shimmer_local_db?.toFixed(2) ?? "—", unit: "dB", ref: "Ref ≤ 0.35 dB" },
    { label: "Syllable Rate", value: kf.syllable_rate_hz?.toFixed(1) ?? "—", unit: "syl/s", ref: "Universal 2.5–6" },
  ];

  return (
    <div className="stack">
      {/* Recording Quality Gate Banner */}
      {rq && rq.grade !== "good" && (
        <div className={`notice ${rq.grade === "poor" ? "error" : "warn"}`} role="status">
          <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
          <div>
            <strong>
              Signal Quality: {rq.grade.toUpperCase()} ({rq.score}/100 · SNR {rq.snr_db} dB)
            </strong>
            {rq.issues?.length > 0 && (
              <div style={{ marginTop: 2 }}>{rq.issues.join(" ")}</div>
            )}
          </div>
        </div>
      )}

      {/* Perturbation Flag Note (when ML prediction differs from clinical threshold) */}
      {cls.typicality?.perturbation_flag && (
        <div className="notice warn" role="status">
          <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
          <div>
            <strong>Clinical threshold note:</strong>{" "}
            {cls.typicality.perturbation_note || "One or more raw perturbation metrics exceeded literature cutoffs."}
          </div>
        </div>
      )}

      {/* Verdict Card */}
      <div className={`panel verdict-card ${typPred}`}>
        <div style={{ display: "flex", alignItems: "flex-start", gap: 14, minWidth: 0, flex: 1 }}>
          <VerdictIcon size={26} color={verdictConfig.color} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap", marginBottom: 6 }}>
              <span className={`pill-badge ${isML ? "cobalt" : ""}`}>
                {isML ? "Ensemble ML (RF + HGB + SVM)" : "Clinical Threshold Heuristic"}
              </span>
              {rq && (
                <span className={`pill-badge ${rq.grade === "good" ? "emerald" : rq.grade === "fair" ? "ochre" : "crimson"}`}>
                  <ShieldCheck size={11} />
                  <span>Signal {rq.grade} ({rq.snr_db} dB SNR)</span>
                </span>
              )}
              <span className="pill-badge mono">
                {result.total_features_extracted} features · {result.processing_ms ?? 0} ms
              </span>
            </div>
            <h2 className="verdict-title">{verdictConfig.title}</h2>
            <p style={{ fontSize: 13.5, color: "var(--ink-secondary)", marginTop: 4 }}>
              {verdictConfig.subtitle}
            </p>
          </div>
        </div>

        <div className="no-print verdict-actions">
          <button
            type="button"
            className="btn btn-sm"
            onClick={onPrintReport}
            title="Print or Save PDF with full Unicode support for all languages (Kannada, Hindi, Arabic, Chinese, etc.)"
          >
            <Printer size={14} />
            <span>Unicode PDF</span>
          </button>
          <button type="button" className="btn btn-sm" onClick={onDownloadJson} title="Export raw JSON telemetry">
            <FileJson size={14} />
            <span>JSON</span>
          </button>
          <button type="button" className="btn btn-ink btn-sm" onClick={onDownloadPdf} disabled={exporting}>
            {exporting ? <Loader2 size={14} className="spin" /> : <Download size={14} />}
            <span>PDF</span>
          </button>
        </div>
      </div>

      {/* Classification Trio */}
      <div className="classification-grid">
        {cards.map((c) => (
          <div key={c.label} className="cls-card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span className="metric-tile-label">{c.label}</span>
              <span className="mono" style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                {c.confidence > 0 ? `${c.confidence}%` : "N/A"}
              </span>
            </div>
            <div className="cls-value">{c.value}</div>
            <div className="conf-track">
              <div className="conf-fill" style={{ width: `${c.confidence}%`, background: c.barColor }} />
            </div>
          </div>
        ))}
      </div>

      {/* Composite Acoustic Quality Index */}
      {vqi && vqi.overall > 0 && (
        <div className="panel panel-tight">
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 16, flexWrap: "wrap", marginBottom: 14 }}>
            <div>
              <div className="eyebrow">Composite Voice Screening Index</div>
              <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 2 }}>{vqi.note}</div>
            </div>
            <div style={{ display: "flex", alignItems: "baseline", gap: 6 }}>
              <span className="mono" style={{ fontSize: 30, fontWeight: 600, lineHeight: 1, color: vqi.band === "strong" ? "var(--emerald)" : vqi.band === "moderate" ? "var(--ochre)" : "var(--crimson)" }}>
                {vqi.overall}
              </span>
              <span className="mono" style={{ fontSize: 13, color: "var(--ink-muted)" }}>/100</span>
            </div>
          </div>

          <div className="subscore-grid">
            {Object.entries(vqi.subscores || {}).map(([key, score]) => (
              <div key={key} className="stack" style={{ gap: 5 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5 }}>
                  <span style={{ fontWeight: 600, color: "var(--ink-secondary)" }}>{SUB_LABELS[key] || key}</span>
                  <span className="mono" style={{ color: "var(--ink-muted)" }}>{score}</span>
                </div>
                <div className="conf-track">
                  <div
                    className="conf-fill"
                    style={{
                      width: `${score}%`,
                      background: score >= 75 ? "#047857" : score >= 50 ? "#0284c7" : "#be123c",
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* 5 Core Acoustic Metric Tiles */}
      <div className="metric-strip">
        {tiles.map((t) => (
          <div key={t.label} className="metric-tile">
            <span className="metric-tile-label">{t.label}</span>
            <div className="metric-tile-value">
              {t.value}
              <span className="metric-tile-unit">{t.unit}</span>
            </div>
            <span className="metric-tile-ref">{t.ref}</span>
          </div>
        ))}
      </div>

      {/* Extended Screening (Fatigue, Disfluency, Affective Prosody, PD Research) */}
      <ExtendedScreening extended={result.extended_screening} />
    </div>
  );
}
