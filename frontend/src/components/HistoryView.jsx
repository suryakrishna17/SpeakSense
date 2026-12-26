import { ArrowUpRight, History, Trash2 } from "lucide-react";

export default function HistoryView({ history = [], onOpen, onDelete, onClear }) {
  if (!history.length) {
    return (
      <div className="panel empty-state fade-up">
        <div className="empty-icon">
          <History size={22} />
        </div>
        <h2 className="section-heading">No saved screenings yet</h2>
        <p style={{ fontSize: 13.5, color: "var(--ink-muted)", maxWidth: 420 }}>
          Completed analyses are stored locally in your browser (never uploaded to a third-party database) so you can revisit or compare them anytime.
        </p>
      </div>
    );
  }

  return (
    <div className="stack-lg fade-up">
      <div className="hero-intro" style={{ marginBottom: 0 }}>
        <div>
          <div className="hero-eyebrow">Local Session Archive</div>
          <h1 className="hero-title">Recent Screenings</h1>
          <p className="hero-subtitle">Stored privately in your browser’s local storage ({history.length} of 10 max).</p>
        </div>
        <button type="button" className="btn btn-danger btn-sm" onClick={onClear}>
          <Trash2 size={14} />
          <span>Clear All</span>
        </button>
      </div>

      <div className="stack">
        {history.map((item) => {
          const r = item.result || {};
          const typ = r.classification?.typicality?.prediction || "unknown";
          const badgeClass = typ === "typical" ? "emerald" : typ === "atypical" ? "crimson" : "ochre";
          return (
            <div key={item.id} className="history-row">
              <div style={{ flex: 1, minWidth: 0 }}>
                <div style={{ fontWeight: 600, fontSize: 14.5, color: "var(--ink)", overflowWrap: "anywhere" }}>{r.filename || "Recording"}</div>
                <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 2 }} className="mono">
                  {new Date(item.savedAt).toLocaleString()} · F0 {r.key_features?.f0_mean_hz ?? 0} Hz · Jitter {r.key_features?.jitter_local_pct ?? 0}%
                </div>
              </div>

              <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                <span className={`pill-badge ${badgeClass}`}>{typ}</span>
                <span className="pill-badge">{r.classification?.age?.prediction || "unknown"}</span>
                <button type="button" className="btn btn-sm" onClick={() => onOpen(item)}>
                  <span>Open</span>
                  <ArrowUpRight size={13} />
                </button>
                <button
                  type="button"
                  className="btn btn-sm btn-ghost"
                  aria-label={`Delete ${r.filename}`}
                  onClick={() => onDelete(item.id)}
                >
                  <Trash2 size={14} />
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
