import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export default function ShapDrivers({ explanation = {} }) {
  const [target, setTarget] = useState("typicality_explanation");
  const [narrow, setNarrow] = useState(() => (typeof window !== "undefined" ? window.innerWidth < 560 : false));

  useEffect(() => {
    const onResize = () => setNarrow(window.innerWidth < 560);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const block = explanation[target] || {};
  const drivers = block.top_features || [];
  const chartData = [...drivers]
    .reverse()
    .map((d) => ({
      label: d.label,
      value: Number(d.shap_value),
      direction: d.direction,
    }));

  const targets = [
    ["typicality_explanation", "Voice Quality"],
    ["age_explanation", "Age Group"],
    ["gender_explanation", "Pitch Profile"],
  ];

  return (
    <div className="panel">
      <div className="panel-header">
        <div>
          <div className="eyebrow">Model Interpretability</div>
          <h3 className="section-heading" style={{ marginTop: 4 }}>Classification Drivers</h3>
        </div>
        <div className="lang-group">
          {targets.map(([id, lbl]) => (
            <button
              key={id}
              type="button"
              className={`lang-btn ${target === id ? "active" : ""}`}
              onClick={() => setTarget(id)}
            >
              {lbl}
            </button>
          ))}
        </div>
      </div>

      {chartData.length > 0 ? (
        <>
          <p style={{ fontSize: 13.5, color: "var(--ink-secondary)", marginBottom: 16 }}>
            Top acoustic features contributing to <strong>{(block.prediction || "").toUpperCase()}</strong>
            {block.method === "shap" ? " via TreeSHAP attribution." : " via Random Forest feature importance."}
          </p>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={chartData} layout="vertical" margin={{ left: narrow ? 4 : 20, right: narrow ? 10 : 20, top: 4, bottom: 4 }}>
              <CartesianGrid stroke="#ece8df" strokeDasharray="3 3" horizontal={false} />
              <XAxis type="number" tick={{ fill: "#646c76", fontSize: 10.5 }} axisLine={{ stroke: "#e4dfd5" }} />
              <YAxis
                type="category"
                dataKey="label"
                width={narrow ? 112 : 155}
                tick={{ fill: "#434b56", fontSize: narrow ? 10.5 : 11.5 }}
                axisLine={false}
                tickLine={false}
              />
              <Tooltip
                contentStyle={{
                  background: "#ffffff",
                  border: "1px solid #cfc8ba",
                  borderRadius: 6,
                  fontSize: 12,
                }}
              />
              <ReferenceLine x={0} stroke="#cfc8ba" />
              <Bar dataKey="value" radius={[0, 4, 4, 0]}>
                {chartData.map((d, i) => (
                  <Cell key={i} fill={d.value >= 0 ? "#1e40af" : "#646c76"} fillOpacity={0.85} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </>
      ) : (
        <div className="empty-state" style={{ padding: "36px 20px" }}>
          <p style={{ fontSize: 14, fontWeight: 600, color: "var(--ink)" }}>
            SHAP attributions require trained ML model weights
          </p>
          <p style={{ fontSize: 13, color: "var(--ink-muted)", maxWidth: 460 }}>
            This screening used SpeakSense’s transparent clinical threshold heuristics. See the{" "}
            <strong>Clinical Checks</strong> tab for exact cutoff comparisons against literature ranges.
          </p>
        </div>
      )}
    </div>
  );
}
