import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import { fetchCatalogue } from "../lib/api";

export default function CatalogueView() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    let alive = true;
    fetchCatalogue()
      .then((res) => alive && setData(res))
      .catch((err) => alive && setError(err.message));
    return () => {
      alive = false;
    };
  }, []);

  if (error) {
    return (
      <div className="notice error">
        <span>Could not load parameter catalogue from API: {error}</span>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="panel empty-state">
        <Loader2 size={22} className="spin" color="#646c76" />
        <p style={{ color: "var(--ink-muted)", fontSize: 13.5 }}>Loading acoustic parameter catalogue…</p>
      </div>
    );
  }

  const categories = Object.entries(data.categories || {});

  return (
    <div className="stack-lg fade-up">
      <div className="hero-intro" style={{ marginBottom: 0 }}>
        <div>
          <div className="hero-eyebrow">Reference Documentation</div>
          <h1 className="hero-title">{data.total_features} Acoustic Parameters</h1>
          <p className="hero-subtitle">
            Every recording uploaded to SpeakSense is normalized to mono 16 kHz PCM-16 WAV and measured across nine acoustic families using Praat (Parselmouth) and Librosa.
          </p>
        </div>
      </div>

      <div className="card-grid">
        {categories.map(([name, info]) => (
          <article key={name} className="panel panel-tight" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <h2 className="section-heading" style={{ fontSize: 19 }}>{name}</h2>
              <span className="pill-badge cobalt mono">{info.count}</span>
            </div>
            <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }} className="mono">
              Unit: {info.unit}
            </div>
            <p style={{ fontSize: 13.5, color: "var(--ink-secondary)", lineHeight: 1.55 }}>
              {info.description}
            </p>
            <div style={{ padding: "10px 12px", borderRadius: 8, background: "var(--canvas)", border: "1px solid var(--rule)", fontSize: 12.5, color: "var(--ink-secondary)" }}>
              <strong style={{ color: "var(--ink)" }}>Clinical note:</strong> {info.relevance}
            </div>
            <div className="tag-cloud">
              {(info.features || []).slice(0, 8).map((f) => (
                <span key={f} className="feature-chip">{f}</span>
              ))}
              {(info.features || []).length > 8 && (
                <span className="feature-chip">+{info.features.length - 8} more</span>
              )}
            </div>
          </article>
        ))}
      </div>
    </div>
  );
}
