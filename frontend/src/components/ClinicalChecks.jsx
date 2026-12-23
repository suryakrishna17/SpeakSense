import { AlertTriangle, CheckCircle2, MinusCircle } from "lucide-react";

const STATUS_META = {
  normal: { label: "Within Range", badge: "emerald", markerColor: "#047857", icon: CheckCircle2 },
  above_normal: { label: "Elevated", badge: "crimson", markerColor: "#b91c1c", icon: AlertTriangle },
  below_normal: { label: "Reduced", badge: "ochre", markerColor: "#b45309", icon: AlertTriangle },
  unmeasured: { label: "Unmeasured", badge: "", markerColor: "#646c76", icon: MinusCircle },
};

export default function ClinicalChecks({ checks = [] }) {
  if (!checks.length) {
    return (
      <div className="panel">
        <p style={{ color: "var(--ink-muted)", fontSize: 13.5 }}>No clinical reference checks available.</p>
      </div>
    );
  }

  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <div className="eyebrow">Reference Ranges</div>
          <h3 className="section-heading" style={{ marginTop: 4 }}>Clinical Threshold Comparison</h3>
        </div>
        <span className="pill-badge">{checks.filter((c) => c.flag).length} outside range</span>
      </div>

      <div className="check-list">
        {checks.map((c) => {
          const meta = STATUS_META[c.status] || STATUS_META.unmeasured;
          const Icon = meta.icon;
          const max = Math.max(c.display_max || c.normal_max * 1.5 || 1, c.value * 1.05);
          const bandLeft = Math.max(0, Math.min(100, (c.normal_min / max) * 100));
          const bandWidth = Math.max(4, Math.min(100 - bandLeft, ((c.normal_max - c.normal_min) / max) * 100));
          const markerPos = Math.max(2, Math.min(98, (c.value / max) * 100));

          return (
            <div key={c.key || c.parameter} className="check-row">
              <div>
                <div style={{ fontWeight: 600, fontSize: 13.5, color: "var(--ink)" }}>{c.parameter}</div>
                <div style={{ fontSize: 12, color: "var(--ink-muted)", marginTop: 2 }}>{c.note}</div>
              </div>

              <div className="stack" style={{ gap: 6 }}>
                <div className="range-track-wrap" aria-label={`${c.parameter} range indicator`}>
                  <div
                    className="range-normal-band"
                    style={{ left: `${bandLeft}%`, width: `${bandWidth}%` }}
                  />
                  {c.status !== "unmeasured" && (
                    <div
                      className="range-marker"
                      style={{ left: `${markerPos}%`, background: meta.markerColor }}
                      title={`Measured: ${c.value} ${c.unit}`}
                    />
                  )}
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, color: "var(--ink-muted)" }} className="mono">
                  <span>0</span>
                  <span>Ref: {c.normal_range}</span>
                  <span>{Math.round(max * 10) / 10}</span>
                </div>
              </div>

              <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-end", gap: 4 }}>
                <span className="mono" style={{ fontSize: 14.5, fontWeight: 600, color: "var(--ink)" }}>
                  {typeof c.value === "number" ? c.value.toFixed(c.unit === "Hz" ? 1 : 2) : c.value}{" "}
                  <span style={{ fontSize: 11.5, color: "var(--ink-muted)", fontWeight: 400 }}>{c.unit}</span>
                </span>
                <span className={`pill-badge ${meta.badge}`}>
                  <Icon size={11} />
                  <span>{meta.label}</span>
                </span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
