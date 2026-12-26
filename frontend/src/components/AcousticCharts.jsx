import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  PolarAngleAxis,
  PolarGrid,
  Radar,
  RadarChart,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function EditorialTooltip({ active, payload, label, unit = "" }) {
  if (!active || !payload?.length) return null;
  const val = payload[0]?.value;
  return (
    <div className="editorial-tooltip mono">
      <div style={{ color: "#646c76", fontSize: 11 }}>{label}</div>
      <div style={{ fontWeight: 600, marginTop: 2 }}>
        {typeof val === "number" ? val.toFixed(2) : "unvoiced"} {typeof val === "number" ? unit : ""}
      </div>
    </div>
  );
}

export function OverviewCharts({ result }) {
  const kf = result.key_features || {};
  const contours = result.contours || {};
  const times = contours.times_sec || [];
  const f0 = contours.f0_hz || [];
  const energy = contours.energy_db || [];
  const wave = contours.waveform || [];

  const contourData = times.map((t, i) => ({
    t: `${t.toFixed(1)}s`,
    f0: f0[i],
    energy: energy[i],
  }));

  const radarData = [
    { metric: "Pitch Stability", score: clamp(100 - (kf.f0_std_hz ?? 0) * 1.4, 0, 100) },
    { metric: "Clarity (HNR)", score: clamp((kf.hnr_mean_db ?? 0) * 3.8, 0, 100) },
    { metric: "Voicing", score: clamp((kf.voiced_fraction ?? 0) * 100, 0, 100) },
    { metric: "Jitter (inv)", score: clamp(100 - (kf.jitter_local_pct ?? 0) * 24, 0, 100) },
    { metric: "Shimmer (inv)", score: clamp(100 - (kf.shimmer_local_db ?? 0) * 85, 0, 100) },
    { metric: "Brightness", score: clamp((kf.spectral_centroid_mean ?? 0) / 38, 0, 100) },
  ];

  const narrative = result.explanation?.clinical?.narrative;
  const flagCount = result.explanation?.clinical?.flag_count ?? 0;

  return (
    <div className="stack">
      {/* Waveform envelope */}
      {wave.length > 0 && (
        <div className="panel panel-tight">
          <div className="panel-header" style={{ marginBottom: 8 }}>
            <span className="eyebrow">Amplitude Envelope</span>
            <span className="mono" style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
              {contours.duration_sec?.toFixed(2) ?? "0.00"} s · {contours.sample_rate ?? 16000} Hz mono
            </span>
          </div>
          <div className="waveform-bars" aria-label="Audio waveform amplitude envelope">
            {wave.map((peak, i) => (
              <div
                key={i}
                className="waveform-bar"
                style={{ height: `${Math.max(5, Math.round(peak * 100))}%` }}
                title={`${((i / wave.length) * (contours.duration_sec || 0)).toFixed(2)}s`}
              />
            ))}
          </div>
        </div>
      )}

      {/* Pitch Contour + Energy Envelope */}
      {contourData.length > 0 && (
        <div className="charts-two-col">
          <div className="panel panel-tight">
            <div className="panel-header" style={{ marginBottom: 12 }}>
              <span className="eyebrow">Fundamental Frequency (F0)</span>
              <span className="mono" style={{ fontSize: 11, color: "var(--ink-muted)" }}>
                shaded: 85–255 Hz
              </span>
            </div>
            <ResponsiveContainer width="100%" height={210}>
              <LineChart data={contourData} margin={{ top: 8, right: 10, left: -16, bottom: 0 }}>
                <CartesianGrid stroke="#ece8df" strokeDasharray="3 3" />
                <ReferenceArea y1={85} y2={255} fill="#047857" fillOpacity={0.07} />
                <XAxis dataKey="t" tick={{ fill: "#646c76", fontSize: 10 }} interval="preserveStartEnd" minTickGap={40} axisLine={{ stroke: "#e4dfd5" }} tickLine={false} />
                <YAxis domain={[50, 450]} tick={{ fill: "#646c76", fontSize: 10 }} axisLine={false} tickLine={false} />
                <Tooltip content={<EditorialTooltip unit="Hz" />} />
                <Line type="monotone" dataKey="f0" stroke="#0f766e" strokeWidth={2.2} dot={false} connectNulls={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="panel panel-tight">
            <div className="panel-header" style={{ marginBottom: 12 }}>
              <span className="eyebrow">Relative Energy Envelope</span>
              <span className="mono" style={{ fontSize: 11, color: "var(--ink-muted)" }}>
                dBFS
              </span>
            </div>
            <ResponsiveContainer width="100%" height={210}>
              <AreaChart data={contourData} margin={{ top: 8, right: 10, left: -16, bottom: 0 }}>
                <CartesianGrid stroke="#ece8df" strokeDasharray="3 3" />
                <XAxis dataKey="t" tick={{ fill: "#646c76", fontSize: 10 }} interval="preserveStartEnd" minTickGap={40} axisLine={{ stroke: "#e4dfd5" }} tickLine={false} />
                <YAxis domain={[-60, 0]} tick={{ fill: "#646c76", fontSize: 10 }} axisLine={false} tickLine={false} />
                <Tooltip content={<EditorialTooltip unit="dB" />} />
                <Area type="monotone" dataKey="energy" stroke="#434b56" fill="#434b56" fillOpacity={0.12} strokeWidth={1.75} isAnimationActive={false} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Radar + Narrative */}
      <div className="charts-two-col">
        <div className="panel panel-tight">
          <div className="panel-header" style={{ marginBottom: 8 }}>
            <span className="eyebrow">Acoustic Balance Index</span>
          </div>
          <ResponsiveContainer width="100%" height={230}>
            <RadarChart data={radarData} margin={{ top: 10, right: 24, bottom: 10, left: 24 }}>
              <PolarGrid stroke="#e4dfd5" />
              <PolarAngleAxis dataKey="metric" tick={{ fill: "#434b56", fontSize: 10.5, fontWeight: 500 }} />
              <Radar
                dataKey="score"
                stroke="#0f766e"
                fill="#0f766e"
                fillOpacity={0.16}
                strokeWidth={2}
              />
            </RadarChart>
          </ResponsiveContainer>
        </div>

        <div className="panel panel-tight" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: 16 }}>
          <div>
            <div className="panel-header" style={{ marginBottom: 12 }}>
              <span className="eyebrow">Clinical Summary</span>
              {flagCount > 0 && <span className="pill-badge ochre">{flagCount} flagged</span>}
            </div>
            <p style={{ fontSize: 14.5, lineHeight: 1.65, color: "var(--ink)" }}>
              {narrative || "No narrative summary available."}
            </p>
          </div>
          <p style={{ fontSize: 11.5, color: "var(--ink-muted)", borderTop: "1px solid var(--rule)", paddingTop: 10 }}>
            {result.explanation?.clinical?.disclaimer ||
              "AI-assisted screening only — not a substitute for clinical diagnosis."}
          </p>
        </div>
      </div>
    </div>
  );
}

export function MfccChart({ mfccs = [] }) {
  const data = mfccs.map((v, i) => ({ name: `M${i + 1}`, value: Number(v.toFixed(2)) }));

  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <div className="eyebrow">Spectral Timbre</div>
          <h3 className="section-heading" style={{ marginTop: 4 }}>MFCC Coefficients (1–13 Mean)</h3>
        </div>
        <span className="pill-badge">Cepstral profile</span>
      </div>
      <p style={{ fontSize: 13.5, color: "var(--ink-secondary)", marginBottom: 16 }}>
        Mel-frequency cepstral coefficients summarize the vocal tract filter shape. Lower indices reflect overall energy and spectral tilt; higher indices capture fine harmonic texture.
      </p>
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={data} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
          <CartesianGrid stroke="#ece8df" strokeDasharray="3 3" vertical={false} />
          <XAxis dataKey="name" tick={{ fill: "#434b56", fontSize: 11 }} axisLine={{ stroke: "#e4dfd5" }} tickLine={false} />
          <YAxis tick={{ fill: "#646c76", fontSize: 11 }} axisLine={false} tickLine={false} />
          <Tooltip content={<EditorialTooltip />} />
          <ReferenceLine y={0} stroke="#cfc8ba" />
          <Bar dataKey="value" radius={[4, 4, 0, 0]}>
            {data.map((entry, idx) => (
              <Cell key={idx} fill={entry.value >= 0 ? "#0f766e" : "#475569"} fillOpacity={0.88} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
