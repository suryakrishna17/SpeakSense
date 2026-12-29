import { Activity, AlertTriangle, HeartPulse, Sparkles, Timer } from "lucide-react";

const EMO_LABELS = {
  calm_neutral: "Calm / Neutral",
  happy_surprised: "Energetic / Positive",
  sad_fearful: "Low / Distressed",
  angry: "Tense / Angry",
};

function levelColor(level) {
  if (level === "elevated") return { badge: "crimson", bar: "#be123c" };
  if (level === "moderate") return { badge: "ochre", bar: "#b45309" };
  if (level === "low") return { badge: "emerald", bar: "#047857" };
  return { badge: "", bar: "#64748b" };
}

export default function ExtendedScreening({ extended }) {
  if (!extended) return null;
  const emo = extended.emotion;
  const fatigue = extended.fatigue_risk;
  const disf = extended.disfluency;
  const pd = extended.parkinsons_research;

  const hasAny = fatigue || disf || emo?.available || pd?.available;
  if (!hasAny) return null;

  const fStyle = levelColor(fatigue?.level);
  const dStyle = levelColor(disf?.level);
  const pdProb = Number(pd?.probabilities?.parkinson ?? 0);
  const pdPred = pd?.prediction || "unknown";
  const pdFlagged = pdPred === "parkinson";

  return (
    <section className="stack" aria-label="Extended acoustic screening">
      <div className="eyebrow" style={{ marginTop: 4 }}>
        <Activity size={13} />
        <span>Extended Acoustic Screening</span>
      </div>

      <div className="card-grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(235px, 1fr))", gap: 14 }}>
        {/* Vocal Fatigue & Hoarseness */}
        {fatigue && (
          <article className="panel panel-tight stack" style={{ gap: 10 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span className="eyebrow" style={{ color: "var(--ink)" }}>
                <HeartPulse size={13} />
                <span>Vocal Fatigue</span>
              </span>
              <span className={`pill-badge ${fStyle.badge}`} style={{ textTransform: "uppercase" }}>
                {fatigue.level}
              </span>
            </div>

            <div style={{ display: "flex", alignItems: "baseline", gap: 6 }}>
              <span className="mono" style={{ fontSize: 26, fontWeight: 600, color: "var(--ink)" }}>
                {fatigue.level === "unmeasured" ? "—" : fatigue.score}
              </span>
              <span className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>/100 risk proxy</span>
            </div>

            <div className="conf-track">
              <div className="conf-fill" style={{ width: `${fatigue.score || 0}%`, background: fStyle.bar }} />
            </div>

            {fatigue.drivers?.length > 0 && (
              <ul style={{ margin: 0, paddingLeft: 16, fontSize: 12, color: "var(--ink-secondary)", lineHeight: 1.45 }}>
                {fatigue.drivers.slice(0, 3).map((d) => (
                  <li key={d}>{d}</li>
                ))}
              </ul>
            )}

            {fatigue.quality_caution && (
              <div style={{ fontSize: 11.5, color: "var(--ochre)", display: "flex", gap: 5, alignItems: "center" }}>
                <AlertTriangle size={12} />
                <span>Noisy/poor signal may inflate score.</span>
              </div>
            )}

            <p style={{ fontSize: 11.5, color: "var(--ink-muted)", margin: 0 }}>{fatigue.note}</p>
          </article>
        )}

        {/* Disfluency / Fluency Timing */}
        {disf && (
          <article className="panel panel-tight stack" style={{ gap: 10 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span className="eyebrow" style={{ color: "var(--ink)" }}>
                <Timer size={13} />
                <span>Disfluency Timing</span>
              </span>
              <span className={`pill-badge ${dStyle.badge}`} style={{ textTransform: "uppercase" }}>
                {disf.level}
              </span>
            </div>

            <div style={{ display: "flex", alignItems: "baseline", gap: 6 }}>
              <span className="mono" style={{ fontSize: 26, fontWeight: 600, color: "var(--ink)" }}>
                {disf.level === "unmeasured" ? "—" : disf.score}
              </span>
              <span className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>/100 break index</span>
            </div>

            <div className="conf-track">
              <div className="conf-fill" style={{ width: `${disf.score || 0}%`, background: dStyle.bar }} />
            </div>

            {disf.markers && Object.keys(disf.markers).length > 0 && (
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                <span className="pill-badge mono">max {disf.markers.max_pause_duration_sec}s</span>
                <span className="pill-badge mono">avg {disf.markers.avg_pause_duration_sec}s</span>
                <span className="pill-badge mono">{disf.markers.pause_rate_per_sec}/s</span>
              </div>
            )}

            <p style={{ fontSize: 11.5, color: "var(--ink-muted)", margin: 0 }}>{disf.note}</p>
          </article>
        )}

        {/* Speech Emotion / Affective Prosody */}
        {emo?.available && (
          <article className="panel panel-tight stack" style={{ gap: 10 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span className="eyebrow" style={{ color: "var(--ink)" }}>
                <Sparkles size={13} />
                <span>Affective Prosody</span>
              </span>
              <span className="pill-badge cobalt mono">
                {Math.round((emo.confidence || 0) * 100)}%
              </span>
            </div>

            <div style={{ fontSize: 18, fontWeight: 700, color: "var(--ink)" }}>
              {EMO_LABELS[emo.prediction] || emo.prediction}
            </div>

            <div className="stack" style={{ gap: 6 }}>
              {Object.entries(emo.probabilities || {})
                .sort((a, b) => b[1] - a[1])
                .map(([cls, p]) => (
                  <div key={cls} style={{ display: "flex", flexDirection: "column", gap: 3 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5 }}>
                      <span style={{ color: "var(--ink-secondary)" }}>{EMO_LABELS[cls] || cls}</span>
                      <span className="mono" style={{ color: "var(--ink-muted)" }}>{Math.round(p * 100)}%</span>
                    </div>
                    <div className="conf-track">
                      <div
                        className="conf-fill"
                        style={{
                          width: `${Math.round(p * 100)}%`,
                          background: cls === emo.prediction ? "#0284c7" : "#94a3b8",
                        }}
                      />
                    </div>
                  </div>
                ))}
            </div>

            <p style={{ fontSize: 11.5, color: "var(--ink-muted)", margin: 0 }}>{emo.note}</p>
          </article>
        )}

        {/* Parkinson's Voice Research Screening */}
        {pd?.available && (
          <article className="panel panel-tight stack" style={{ gap: 10, borderColor: pdFlagged ? "rgba(190,18,60,0.3)" : undefined }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <span className="eyebrow" style={{ color: "var(--ink)" }}>
                <AlertTriangle size={13} />
                <span>Parkinson&apos;s Proxy</span>
              </span>
              <span className="pill-badge ochre" style={{ fontSize: 10 }}>RESEARCH ONLY</span>
            </div>

            <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", gap: 8 }}>
              <span style={{ fontSize: 17, fontWeight: 700, color: pdFlagged ? "var(--crimson)" : "var(--emerald)" }}>
                {pdFlagged ? "Elevated PD-like signal" : "Control-like signal"}
              </span>
              <span className="mono" style={{ fontSize: 13, color: "var(--ink-muted)" }}>
                {Math.round(pdProb * 100)}%
              </span>
            </div>

            <div className="conf-track">
              <div
                className="conf-fill"
                style={{
                  width: `${Math.round(pdProb * 100)}%`,
                  background: pdFlagged ? "#be123c" : "#047857",
                }}
              />
            </div>

            <p style={{ fontSize: 11.5, color: "var(--ink-muted)", margin: 0, lineHeight: 1.45 }}>
              {pd.note}
            </p>
          </article>
        )}
      </div>
    </section>
  );
}
