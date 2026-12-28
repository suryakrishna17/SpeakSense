import { useMemo, useState } from "react";
import { Download } from "lucide-react";

function categorizeFeature(name) {
  if (name.startsWith("mfcc_")) return "MFCCs";
  if (name.startsWith("f0_")) return "Pitch (F0)";
  if (name.startsWith("jitter_")) return "Jitter";
  if (name.startsWith("shimmer_")) return "Shimmer";
  if (name.startsWith("hnr_")) return "HNR";
  if (name.startsWith("spectral_") || name.startsWith("zcr_")) return "Spectral";
  if (name.startsWith("f1_") || name.startsWith("f2_") || name.startsWith("f3_")) return "Formants";
  if (name.startsWith("rms_")) return "Energy / RMS";
  return "Temporal";
}

export default function FeatureExplorer({ features = {}, filename = "analysis" }) {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("All");

  const rows = useMemo(() => {
    return Object.entries(features).map(([key, value]) => ({
      key,
      category: categorizeFeature(key),
      value,
    }));
  }, [features]);

  const categories = useMemo(() => {
    const set = new Set(rows.map((r) => r.category));
    return ["All", ...Array.from(set).sort()];
  }, [rows]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return rows.filter((r) => {
      if (category !== "All" && r.category !== category) return false;
      if (q && !r.key.toLowerCase().includes(q) && !r.category.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [rows, query, category]);

  const exportCsv = () => {
    const csvCell = (val) => {
      if (typeof val === "number") return Number.isFinite(val) ? String(val) : "";
      const s = String(val ?? "");
      const safe = /^[=+\-@\t\r]/.test(s) ? `'${s}` : s;
      return `"${safe.replaceAll('"', '""')}"`;
    };
    const csv = [
      "parameter,category,value",
      ...filtered.map((r) => `${csvCell(r.key)},${csvCell(r.category)},${csvCell(r.value)}`),
    ].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const safeName = (filename || "analysis").replace(/\.[^/.]+$/, "").replace(/[^A-Za-z0-9._-]+/g, "_") || "analysis";
    a.href = url;
    a.download = `SpeakSense_${safeName}_features.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <div className="panel stack">
      <div className="panel-header" style={{ marginBottom: 0 }}>
        <div>
          <div className="eyebrow">Full Acoustic Vector</div>
          <h3 className="section-heading" style={{ marginTop: 4 }}>
            All Extracted Parameters ({rows.length})
          </h3>
        </div>
        <button type="button" className="btn btn-sm" onClick={exportCsv}>
          <Download size={13} />
          <span>Export CSV</span>
        </button>
      </div>

      <div className="toolbar">
        <input
          type="search"
          className="search-input"
          placeholder="Search parameter (e.g. jitter, mfcc_1, f0, formant)…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          aria-label="Search acoustic parameters"
        />
        <select
          className="select-input"
          value={category}
          onChange={(e) => setCategory(e.target.value)}
          aria-label="Filter by parameter category"
        >
          {categories.map((c) => (
            <option key={c} value={c}>{c}</option>
          ))}
        </select>
      </div>

      <div className="data-table-wrap" style={{ maxHeight: 420, overflowY: "auto" }}>
        <table className="data-table">
          <thead>
            <tr>
              <th>Parameter</th>
              <th>Category</th>
              <th style={{ textAlign: "right" }}>Value</th>
            </tr>
          </thead>
          <tbody>
            {filtered.map((r) => (
              <tr key={r.key}>
                <td className="mono" style={{ color: "var(--ink)", fontWeight: 500 }}>{r.key}</td>
                <td><span className="pill-badge">{r.category}</span></td>
                <td className="mono" style={{ textAlign: "right", color: "var(--ink)" }}>
                  {typeof r.value === "number" ? r.value.toFixed(5) : String(r.value)}
                </td>
              </tr>
            ))}
            {filtered.length === 0 && (
              <tr>
                <td colSpan={3} style={{ textAlign: "center", padding: 24, color: "var(--ink-muted)" }}>
                  No parameters match “{query}”.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
