import { useState } from "react";
import { Check, Copy, Download, MessageSquareText } from "lucide-react";
import { fmtTime } from "../lib/storage";

const SPEAKER_ACCENTS = ["#1e40af", "#047857", "#b45309", "#b91c1c", "#434b56"];

export default function TranscriptPanel({ transcript }) {
  const [copied, setCopied] = useState(false);

  if (!transcript) return null;

  const segments = transcript.segments || [];
  const fullText =
    transcript.transcription ||
    segments
      .map((s) => s.transcription)
      .filter(Boolean)
      .join(" ");

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(fullText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleDownloadTxt = () => {
    const lines = segments.length
      ? segments.map((s) => `[${s.speaker || "speaker-1"}] [${fmtTime(s.start)} -> ${fmtTime(s.end)}]\n${s.transcription || ""}`)
      : [fullText];
    const blob = new Blob([lines.join("\n\n")], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `SpeakSense_transcript_${transcript.language || "kn"}.txt`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <section className="panel fade-up">
      <div className="panel-header">
        <div>
          <div className="eyebrow">
            <MessageSquareText size={13} />
            <span>Speech Transcript</span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 6, flexWrap: "wrap" }}>
            <span className="pill-badge cobalt">{(transcript.language || "auto").toUpperCase()}</span>
            {transcript.engine && (
              <span className="pill-badge">
                {transcript.engine === "groq" ? "Groq Whisper" : transcript.engine}
              </span>
            )}
            {transcript.diarized && (
              <span className="pill-badge emerald">{transcript.num_speakers} speakers diarized</span>
            )}
          </div>
        </div>

        {fullText && (
          <div style={{ display: "flex", gap: 8 }}>
            <button type="button" className="btn btn-sm" onClick={handleCopy}>
              {copied ? <Check size={13} color="#047857" /> : <Copy size={13} />}
              <span>{copied ? "Copied" : "Copy"}</span>
            </button>
            <button type="button" className="btn btn-sm" onClick={handleDownloadTxt}>
              <Download size={13} />
              <span>TXT</span>
            </button>
          </div>
        )}
      </div>

      {segments.length > 0 ? (
        <div className="transcript-list">
          {segments.map((seg, i) => {
            const idx = parseInt((seg.speaker || "speaker-1").split("-")[1], 10) || 1;
            const accent = SPEAKER_ACCENTS[(idx - 1) % SPEAKER_ACCENTS.length];
            return (
              <div key={i} className="transcript-item" style={{ borderLeft: `3px solid ${accent}` }}>
                <div className="transcript-meta">
                  <span style={{ fontWeight: 700, color: accent, textTransform: "uppercase", letterSpacing: "0.04em" }}>
                    {seg.speaker || "speaker-1"}
                  </span>
                  <span className="mono" style={{ color: "var(--ink-muted)" }}>
                    {fmtTime(seg.start)} → {fmtTime(seg.end)}
                  </span>
                </div>
                <div className="transcript-text">
                  {seg.transcription?.trim() || (
                    <span style={{ color: "var(--ink-muted)", fontStyle: "italic" }}>[no speech detected]</span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      ) : fullText ? (
        <p className="transcript-text">{fullText}</p>
      ) : (
        <p style={{ color: "var(--ink-muted)", fontSize: 13.5 }}>No speech content detected in recording.</p>
      )}
    </section>
  );
}
