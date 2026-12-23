import { AlertTriangle, CheckCircle2, Download, HelpCircle, Loader2 } from "lucide-react";

function pct(val) {
  const n = Number(val);
  return Number.isFinite(n) && n > 0 ? Math.round(n * 100) : 0;
}

export default function DiagnosticHeader({ result, onDownloadPdf, exporting }) {
  const cls = result.classification || {};
  const kf = result.key_features || {};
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

  const cards = [
    {
      label: "Age Group",
      value: cls.age?.prediction || "unknown",
      confidence: pct(cls.age?.confidence),
      barColor: "#1e40af",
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
    { label: "Pitch (F0)", value: kf.f0_mean_hz?.toFixed(1) ?? "—", unit: "Hz", ref: "85–255 adult" },
    { label: "Clarity (HNR)", value: kf.hnr_mean_db?.toFixed(1) ?? "—", unit: "dB", ref: "Normal ≥ 20" },
    { label: "Jitter", value: kf.jitter_local_pct?.toFixed(2) ?? "—", unit: "%", ref: "Ref ≤ 1.04%" },
    { label: "Shimmer", value: kf.shimmer_local_db?.toFixed(2) ?? "—", unit: "dB", ref: "Ref ≤ 0.35 dB" },
    { label: "Voicing", value: kf.voiced_fraction != null ? Math.round(kf.voiced_fraction * 100) : "—", unit: "%", ref: "Ref ≥ 50%" },
  ];

  return (
    <div className="stack">
      {/* Verdict Card */}
      <div className={`panel verdict-card ${typPred}`}>
        <div style={{ display: "flex", alignItems: "flex-start", gap: 14, minWidth: 0 }}>
          <VerdictIcon size={26} color={verdictConfig.color} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap", marginBottom: 6 }}>
              <span className={`pill-badge ${isML ? "cobalt" : ""}`}>
                {isML ? "Ensemble ML (RF + XGB + SVM)" : "Clinical Threshold Heuristic"}
              </span>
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

        <button type="button" className="btn btn-ink" onClick={onDownloadPdf} disabled={exporting}>
          {exporting ? <Loader2 size={15} className="spin" /> : <Download size={15} />}
          <span>Download PDF</span>
        </button>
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
              <div
                className="conf-fill"
                style={{ width: `${c.confidence}%`, background: c.barColor }}
              />
            </div>
          </div>
        ))}
      </div>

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
    </div>
  );
}
