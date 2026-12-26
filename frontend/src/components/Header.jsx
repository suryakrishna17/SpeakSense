import { Activity, BookOpen, BrainCircuit, GitCompareArrows, History } from "lucide-react";

const STATUS_LABEL = {
  online: "API Online",
  waking: "Waking server…",
  offline: "API Offline",
};

export default function Header({ view, onNavigate, apiStatus, historyCount }) {
  const navItems = [
    { id: "analyze", label: "Analyze", icon: Activity },
    { id: "compare", label: "Compare", icon: GitCompareArrows },
    { id: "models", label: "Models", icon: BrainCircuit },
    { id: "catalogue", label: "Parameters", icon: BookOpen },
    { id: "history", label: "History", icon: History, count: historyCount },
  ];

  return (
    <header className="masthead">
      <div className="masthead-top">
        <button type="button" className="brand" onClick={() => onNavigate("analyze")}>
          <div className="brand-mark" aria-hidden="true">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
              <path
                d="M3 12h2.5l2-6.5L11 18.5l2.8-9.5 2 5 1.7-2H21"
                stroke="#F7F5F0"
                strokeWidth="2.1"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </div>
          <div>
            <div className="brand-name">SpeakSense</div>
            <div className="brand-tag">Clinical Acoustic Engine</div>
          </div>
        </button>

        <div className="api-status api-status-mobile" role="status" aria-live="polite">
          <span className={`status-dot ${apiStatus}`} />
          <span>{STATUS_LABEL[apiStatus] || "Checking…"}</span>
        </div>
      </div>

      <nav className="nav-tabs" aria-label="Primary navigation">
        {navItems.map(({ id, label, icon: Icon, count }) => (
          <button
            key={id}
            type="button"
            onClick={() => onNavigate(id)}
            className={`nav-tab ${view === id ? "active" : ""}`}
            aria-current={view === id ? "page" : undefined}
          >
            <Icon size={14} strokeWidth={2} />
            <span>{label}</span>
            {typeof count === "number" && count > 0 && (
              <span className="nav-count">{count}</span>
            )}
          </button>
        ))}
      </nav>

      <div className="api-status api-status-desktop" role="status" aria-live="polite">
        <span className={`status-dot ${apiStatus}`} />
        <span>{STATUS_LABEL[apiStatus] || "Checking API…"}</span>
      </div>
    </header>
  );
}
