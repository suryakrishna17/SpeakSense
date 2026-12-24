import { useEffect, useState } from "react";
import { BrainCircuit, Database, Loader2, ShieldCheck } from "lucide-react";
import { fetchModelMetrics } from "../lib/api";

const TASK_TITLES = {
  age_classification: "Age Group (Adult vs Child)",
  gender_classification: "Pitch Profile (Male vs Female)",
  typicality_classification: "Dysarthria Screening (Typical vs Atypical)",
};

function fmtPct(v) {
  return typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "—";
}

export default function ModelsView() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    let alive = true;
    fetchModelMetrics()
      .then((res) => alive && setData(res))
      .catch((err) => alive && setError(err.message));
    return () => {
      alive = false;
    };
  }, []);

  if (error) {
    return (
      <div className="notice error">
        <span>Could not load model benchmarks: {error}</span>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="panel empty-state">
        <Loader2 size={22} className="spin" color="#646c76" />
        <p style={{ color: "var(--ink-muted)", fontSize: 13.5 }}>Loading trained model benchmarks…</p>
      </div>
    );
  }

  if (!data.available) {
    return (
      <div className="panel empty-state fade-up">
        <div className="empty-icon">
          <BrainCircuit size={22} />
        </div>
        <h2 className="section-heading">Clinical heuristic mode active</h2>
        <p style={{ fontSize: 13.5, color: "var(--ink-muted)", maxWidth: 440 }}>
          No trained ensemble weights are currently loaded on the API. Run{" "}
          <span className="mono">python scripts/download_and_train.py</span> to train on open speech datasets.
        </p>
      </div>
    );
  }

  const models = Object.entries(data.models || {});

  return (
    <div className="stack-lg fade-up">
      <div className="hero-intro" style={{ marginBottom: 0 }}>
        <div>
          <div className="hero-eyebrow">Model Card &amp; Validation</div>
          <h1 className="hero-title">Speaker-Disjoint Benchmarks</h1>
          <p className="hero-subtitle">
            {data.stack}. Evaluated via <strong>{data.cv_policy}</strong> so no speaker ever appears in both training and validation folds.
          </p>
        </div>
        {data.trained_at && (
          <span className="pill-badge mono">
            <ShieldCheck size={12} />
            <span>Trained {new Date(data.trained_at).toLocaleDateString()}</span>
          </span>
        )}
      </div>

      {/* Model Cards */}
      <div className="card-grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))" }}>
        {models.map(([task, m]) => {
          if (m.skipped) return null;
          const labels = m.labels || [];
          const cm = m.confusion_matrix || [];
          return (
            <article key={task} className="panel panel-tight stack">
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                  <h2 className="section-heading" style={{ fontSize: 19 }}>{TASK_TITLES[task] || task}</h2>
                  <span className="pill-badge cobalt mono">{m.model_size_kb} KB</span>
                </div>
                <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 4 }}>
                  {m.dataset}
                </div>
              </div>

              <div className="metric-strip" style={{ gridTemplateColumns: "repeat(2, 1fr)" }}>
                <div className="metric-tile">
                  <span className="metric-tile-label">Balanced Acc</span>
                  <div className="metric-tile-value" style={{ fontSize: 20 }}>{fmtPct(m.balanced_accuracy)}</div>
                </div>
                <div className="metric-tile">
                  <span className="metric-tile-label">Weighted F1</span>
                  <div className="metric-tile-value" style={{ fontSize: 20 }}>{fmtPct(m.f1_weighted)}</div>
                </div>
                <div className="metric-tile">
                  <span className="metric-tile-label">ROC-AUC</span>
                  <div className="metric-tile-value" style={{ fontSize: 20 }}>
                    {typeof m.roc_auc === "number" ? m.roc_auc.toFixed(3) : "—"}
                  </div>
                </div>
                <div className="metric-tile">
                  <span className="metric-tile-label">Data Pool</span>
                  <div className="metric-tile-value" style={{ fontSize: 17 }}>
                    {m.samples}
                    <span className="metric-tile-unit">/ {m.unique_speakers} spk</span>
                  </div>
                </div>
              </div>

              {cm.length > 0 && labels.length > 0 && (
                <div>
                  <div className="eyebrow" style={{ marginBottom: 6 }}>Confusion Matrix (Out-of-Fold)</div>
                  <div className="data-table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Actual \ Pred</th>
                          {labels.map((l) => (
                            <th key={l} style={{ textAlign: "center" }}>{l}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {cm.map((row, ri) => (
                          <tr key={labels[ri]}>
                            <td style={{ fontWeight: 600, color: "var(--ink)" }}>{labels[ri]}</td>
                            {row.map((val, ci) => (
                              <td
                                key={ci}
                                className="mono"
                                style={{
                                  textAlign: "center",
                                  fontWeight: ri === ci ? 700 : 400,
                                  color: ri === ci ? "var(--emerald)" : "var(--ink-secondary)",
                                  background: ri === ci ? "var(--emerald-soft)" : undefined,
                                }}
                              >
                                {val}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }} className="mono">
                {m.cv_strategy}
              </div>
            </article>
          );
        })}
      </div>

      {/* Dataset Provenance */}
      {data.datasets?.length > 0 && (
        <section className="panel panel-tight">
          <div className="panel-header">
            <span className="eyebrow">
              <Database size={13} />
              <span>Training Dataset Provenance</span>
            </span>
          </div>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Dataset</th>
                  <th>Source Repository</th>
                  <th>Role</th>
                </tr>
              </thead>
              <tbody>
                {data.datasets.map((ds) => (
                  <tr key={ds.repo}>
                    <td style={{ fontWeight: 600, color: "var(--ink)" }}>{ds.name}</td>
                    <td className="mono">{ds.repo}</td>
                    <td>{ds.role}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
