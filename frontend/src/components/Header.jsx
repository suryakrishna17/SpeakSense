import { Activity, BookOpen, BrainCircuit, GitCompareArrows, History } from "lucide-react";

const STATUS_LABEL = {
  online: "API Online",
  waking: "Waking…",
  offline: "API Offline",
};

const NAV_ITEMS = [
  { id: "analyze", label: "Analyze", color: "#F88CD4", icon: Activity },
  { id: "compare", label: "Compare", color: "#DEF141", icon: GitCompareArrows },
  { id: "models", label: "Models", color: "#5C31FF", icon: BrainCircuit },
  { id: "catalogue", label: "Parameters", color: "#F88CD4", icon: BookOpen },
  { id: "history", label: "History", color: "#DEF141", icon: History },
];

export default function Header({ view, onNavigate, apiStatus, historyCount, darkSurface = false }) {
  return (
    <header className={`gm-nav ${darkSurface ? "is-dark" : "is-light"}`}>
      <div className="gm-nav-inner">
        <div className="gm-nav-top">
          <button type="button" className="gm-wordmark" onClick={() => onNavigate("analyze")}>
            SPEAK<span className="gm-wordmark-dot">.</span>SENSE
          </button>

          <div className="api-status api-status-mobile" role="status" aria-live="polite">
            <span className={`status-dot ${apiStatus}`} />
            <span>{STATUS_LABEL[apiStatus] || "Init…"}</span>
          </div>
        </div>

        <nav className="gm-nav-links" aria-label="Primary navigation">
          {NAV_ITEMS.map(({ id, label, color }) => {
            const active = view === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onNavigate(id)}
                className={`gm-nav-link ${active ? "is-active" : ""}`}
                style={{ "--accent-line": color }}
                aria-current={active ? "page" : undefined}
              >
                <span>{label}</span>
                {id === "history" && historyCount > 0 && (
                  <span className="gm-nav-count mono">{historyCount}</span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="api-status api-status-desktop" role="status" aria-live="polite">
          <span className={`status-dot ${apiStatus}`} />
          <span>{STATUS_LABEL[apiStatus] || "Checking…"}</span>
        </div>
      </div>
    </header>
  );
}
