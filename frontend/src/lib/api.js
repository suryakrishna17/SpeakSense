const rawBase = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
export const API_BASE = rawBase.replace(/\/+$/, "");

async function parseError(res, fallback) {
  try {
    const data = await res.json();
    return data.detail || data.error || fallback;
  } catch {
    return fallback;
  }
}

export async function fetchHealth(timeoutMs = 15000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${API_BASE}/health`, { signal: controller.signal });
    if (!res.ok) throw new Error("API unavailable");
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

export async function fetchCatalogue() {
  const res = await fetch(`${API_BASE}/features/catalogue`);
  if (!res.ok) throw new Error(await parseError(res, "Could not load feature catalogue."));
  return res.json();
}

export async function fetchModelMetrics() {
  const res = await fetch(`${API_BASE}/models/metrics`);
  if (!res.ok) throw new Error(await parseError(res, "Could not load model metrics."));
  return res.json();
}

export async function fetchDemoSample() {
  const res = await fetch(`${API_BASE}/demo/sample`);
  if (!res.ok) throw new Error(await parseError(res, "Demo sample audio is unavailable."));
  const blob = await res.blob();
  return new File([blob], "speaksense_demo.wav", { type: "audio/wav" });
}

export async function analyzeAudioFile(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/analyze`, { method: "POST", body: form });
  if (!res.ok) throw new Error(await parseError(res, "Acoustic analysis failed."));
  return res.json();
}

export async function transcribeAudioFile(file, language = "auto") {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(
    `${API_BASE}/transcribe/diarized?language=${encodeURIComponent(language)}`,
    { method: "POST", body: form }
  );
  if (!res.ok) throw new Error(await parseError(res, "Speech transcription failed."));
  return res.json();
}

export async function translateAudioFile(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/translate`, { method: "POST", body: form });
  if (!res.ok) throw new Error(await parseError(res, "Audio translation failed."));
  return res.json();
}

export async function downloadPdfReport({ result, transcriptSegments = [], filename }) {
  const payload = {
    filename: filename || result.filename || "analysis.wav",
    classification: result.classification,
    key_features: result.key_features || {},
    all_features: result.all_features || {},
    explanation: result.explanation || null,
    transcript_segments: transcriptSegments.map((s) => ({
      speaker: s.speaker || "speaker-1",
      start: s.start || 0,
      end: s.end || 0,
      transcription: s.transcription || "",
    })),
  };

  const res = await fetch(`${API_BASE}/report`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseError(res, "PDF generation failed."));

  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  const safeBase =
    (payload.filename || "analysis")
      .replace(/\.[^/.]+$/, "")
      .replace(/[^A-Za-z0-9._-]+/g, "_")
      .slice(0, 64) || "analysis";
  a.href = url;
  a.download = `SpeakSense_${safeBase}_report.pdf`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadJsonFile(data, filename) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
