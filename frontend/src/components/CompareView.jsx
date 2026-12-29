import { useState } from "react";
import { AlertTriangle, CheckCircle2, GitCompareArrows } from "lucide-react";
import {
  Legend,
  PolarAngleAxis,
  PolarGrid,
  Radar,
  RadarChart,
  ResponsiveContainer,
} from "recharts";

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

const METRICS = [
  ["f0_mean_hz", "F0 Pitch Mean", "Hz", 1],
  ["f0_std_hz", "Pitch Variability (SD)", "Hz", 1],
  ["jitter_local_pct", "Jitter (Local)", "%", 3],
  ["shimmer_local_db", "Shimmer (Local)", "dB", 3],
  ["hnr_mean_db", "HNR Clarity", "dB", 2],
  ["voiced_fraction", "Voiced Fraction", "", 3],
  ["pause_count", "Pause Count", "", 0],
  ["f1_mean_hz", "Formant F1", "Hz", 1],
  ["f2_mean_hz", "Formant F2", "Hz", 1],
  ["spectral_centroid_mean", "Spectral Centroid", "Hz", 1],
];

export default function CompareView({ history = [] }) {
  const [idA, setIdA] = useState(history[0]?.id || "");
  const [idB, setIdB] = useState(history[1]?.id || "");

  if (history.length < 2) {
    return (
      <div className="panel empty-state fade-up">
        <div className="empty-icon">
          <GitCompareArrows size={22} />
        </div>
        <h2 className="section-heading">Compare two recordings</h2>
        <p style={{ fontSize: 13.5, color: "var(--ink-muted)", maxWidth: 420 }}>
          Analyze at least two audio samples in the workspace. Completed screenings are saved locally in your browser so you can compare perturbation deltas side by side.
        </p>
      </div>
    );
  }

  const entryA = history.find((h) => h.id === idA) || history[0];
  const entryB = history.find((h) => h.id === idB) || history[1];
  const a = entryA.result?.key_features || {};
  const b = entryB.result?.key_features || {};

  const radarData = [
    {
      metric: "Pitch Stability",
      A: clamp(100 - (a.f0_std_hz ?? 0) * 1.4, 0, 100),
      B: clamp(100 - (b.f0_std_hz ?? 0) * 1.4, 0, 100),
    },
    {
      metric: "Clarity (HNR)",
      A: clamp((a.hnr_mean_db ?? 0) * 3.8, 0, 100),
      B: clamp((b.hnr_mean_db ?? 0) * 3.8, 0, 100),
    },
    {
      metric: "Voicing",
      A: clamp((a.voiced_fraction ?? 0) * 100, 0, 100),
      B: clamp((b.voiced_fraction ?? 0) * 100, 0, 100),
    },
    {
      metric: "Jitter (inv)",
      A: clamp(100 - (a.jitter_local_pct ?? 0) * 24, 0, 100),
      B: clamp(100 - (b.jitter_local_pct ?? 0) * 24, 0, 100),
    },
    {
      metric: "Shimmer (inv)",
      A: clamp(100 - (a.shimmer_local_db ?? 0) * 85, 0, 100),
      B: clamp(100 - (b.shimmer_local_db ?? 0) * 85, 0, 100),
    },
    {
      metric: "Brightness",
      A: clamp((a.spectral_centroid_mean ?? 0) / 38, 0, 100),
      B: clamp((b.spectral_centroid_mean ?? 0) / 38, 0, 100),
    },
  ];

  const optionLabel = (h) =>
    `${h.result?.filename || "Recording"} (${new Date(h.savedAt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })})`;

  // Longitudinal fatigue & clarity trend summary (Sample B vs Sample A)
  const dShim = Number(b.shimmer_local_db ?? 0) - Number(a.shimmer_local_db ?? 0);
  const dJit = Number(b.jitter_local_pct ?? 0) - Number(a.jitter_local_pct ?? 0);
  const dHnr = Number(b.hnr_mean_db ?? 0) - Number(a.hnr_mean_db ?? 0);
  const fatigueTrend =
    dShim >= 0.12 || dJit >= 0.45 || dHnr <= -2.5
      ? {
          kind: "warn",
          title: "Possible Vocal Fatigue / Strain Trend (B vs A)",
          detail: `Δ Shimmer ${dShim >= 0 ? "+" : ""}${dShim.toFixed(2)} dB · Δ Jitter ${dJit >= 0 ? "+" : ""}${dJit.toFixed(2)}% · Δ HNR ${dHnr >= 0 ? "+" : ""}${dHnr.toFixed(1)} dB`,
        }
      : dShim <= -0.12 || dHnr >= 2.5
      ? {
          kind: "ok",
          title: "Voice Stability Improved (B vs A)",
          detail: `Δ Shimmer ${dShim >= 0 ? "+" : ""}${dShim.toFixed(2)} dB · Δ HNR ${dHnr >= 0 ? "+" : ""}${dHnr.toFixed(1)} dB`,
        }
      : null;

  return (
    <div className="stack-lg fade-up">
      {fatigueTrend && (
        <div
          className={`notice ${fatigueTrend.kind === "warn" ? "warn" : ""}`}
          style={fatigueTrend.kind === "ok" ? { background: "var(--emerald-soft)", borderColor: "rgba(4,120,87,0.25)", color: "var(--emerald)" } : undefined}
          role="status"
        >
          {fatigueTrend.kind === "warn" ? (
            <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
          ) : (
            <CheckCircle2 size={16} style={{ flexShrink: 0, marginTop: 1 }} />
          )}
          <div>
            <strong>{fatigueTrend.title}</strong>
            <div className="mono" style={{ fontSize: 12, marginTop: 2 }}>{fatigueTrend.detail}</div>
          </div>
        </div>
      )}
      <div className="charts-two-col">
        <div className="panel panel-tight">
          <div className="eyebrow" style={{ color: "#0f766e", marginBottom: 8 }}>Sample A (Teal)</div>
          <select className="select-input" style={{ width: "100%" }} value={entryA.id} onChange={(e) => setIdA(e.target.value)}>
            {history.map((h) => (
              <option key={h.id} value={h.id}>{optionLabel(h)}</option>
            ))}
          </select>
        </div>
        <div className="panel panel-tight">
          <div className="eyebrow" style={{ color: "#0284c7", marginBottom: 8 }}>Sample B (Sky)</div>
          <select className="select-input" style={{ width: "100%" }} value={entryB.id} onChange={(e) => setIdB(e.target.value)}>
            {history.map((h) => (
              <option key={h.id} value={h.id}>{optionLabel(h)}</option>
            ))}
          </select>
        </div>
      </div>

      <div className="charts-two-col" style={{ alignItems: "start" }}>
        <div className="panel panel-tight">
          <div className="panel-header" style={{ marginBottom: 8 }}>
            <span className="eyebrow">Overlaid Voice Balance</span>
          </div>
          <ResponsiveContainer width="100%" height={290}>
            <RadarChart data={radarData} margin={{ top: 12, right: 24, bottom: 12, left: 24 }}>
              <PolarGrid stroke="#e4dfd5" />
              <PolarAngleAxis dataKey="metric" tick={{ fill: "#434b56", fontSize: 10.5 }} />
              <Radar name="Sample A" dataKey="A" stroke="#0f766e" fill="#0f766e" fillOpacity={0.16} strokeWidth={2} />
              <Radar name="Sample B" dataKey="B" stroke="#0284c7" fill="#0284c7" fillOpacity={0.14} strokeWidth={2} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
            </RadarChart>
          </ResponsiveContainer>
        </div>

        <div className="panel panel-tight">
          <div className="panel-header" style={{ marginBottom: 12 }}>
            <span className="eyebrow">Parameter Deltas (B − A)</span>
          </div>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th style={{ textAlign: "right" }}>A</th>
                  <th style={{ textAlign: "right" }}>B</th>
                  <th style={{ textAlign: "right" }}>Δ</th>
                </tr>
              </thead>
              <tbody>
                {METRICS.map(([key, lbl, unit, digits]) => {
                  const va = Number(a[key] ?? 0);
                  const vb = Number(b[key] ?? 0);
                  const delta = vb - va;
                  const sign = delta > 0 ? "+" : "";
                  return (
                    <tr key={key}>
                      <td style={{ color: "var(--ink)", fontWeight: 500 }}>
                        {lbl}{unit ? <span style={{ color: "var(--ink-muted)", fontSize: 11 }}> ({unit})</span> : ""}
                      </td>
                      <td className="mono" style={{ textAlign: "right" }}>{va.toFixed(digits)}</td>
                      <td className="mono" style={{ textAlign: "right" }}>{vb.toFixed(digits)}</td>
                      <td className="mono" style={{ textAlign: "right", color: "var(--ink)", fontWeight: 600 }}>
                        {sign}{delta.toFixed(digits)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
