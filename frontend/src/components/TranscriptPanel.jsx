import { useState } from "react";
import { Check, Copy, Download, MessageSquareText } from "lucide-react";
import { fmtTime } from "../lib/storage";

const SPEAKER_ACCENTS = ["#1e40af", "#047857", "#b45309", "#b91c1c", "#434b56"];

function toSrtTime(sec = 0, sep = ",") {
  const s = Math.max(0, Number(sec) || 0);
  const hh = Math.floor(s / 3600);
  const mm = Math.floor((s % 3600) / 60);
  const ss = Math.floor(s % 60);
  const ms = Math.round((s - Math.floor(s)) * 1000);
  return `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}${sep}${String(ms).padStart(3, "0")}`;
}

function downloadBlob(content, filename, type) {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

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
  const lang = (transcript.language || "auto").toUpperCase();
  const taskLabel = transcript.task === "translate" ? "English Translation" : "Speech Transcript";
  const dir = transcript.is_rtl ? "rtl" : "auto";
  const baseName = `SpeakSense_${transcript.task === "translate" ? "translation_en" : `transcript_${lang.toLowerCase()}`}`;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(fullText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleExportTxt = () => {
    const lines = segments.length
      ? segments.map((s) => `[${s.speaker || "speaker-1"}] [${fmtTime(s.start)} -> ${fmtTime(s.end)}]\n${s.transcription || ""}`)
      : [fullText];
    downloadBlob(lines.join("\n\n"), `${baseName}.txt`, "text/plain;charset=utf-8");
  };

  const handleExportSrt = () => {
    const rows = segments.length
      ? segments
      : [{ start: 0, end: transcript.duration_sec || 5, transcription: fullText }];
    const body = rows
      .map((s, i) => `${i + 1}\n${toSrtTime(s.start, ",")} --> ${toSrtTime(s.end, ",")}\n${(s.transcription || "").trim()}`)
      .join("\n\n");
    downloadBlob(body, `${baseName}.srt`, "text/plain;charset=utf-8");
  };

  const handleExportVtt = () => {
    const rows = segments.length
      ? segments
      : [{ start: 0, end: transcript.duration_sec || 5, transcription: fullText }];
    const body =
      "WEBVTT\n\n" +
      rows
        .map((s) => `${toSrtTime(s.start, ".")} --> ${toSrtTime(s.end, ".")}\n${(s.transcription || "").trim()}`)
        .join("\n\n");
    downloadBlob(body, `${baseName}.vtt`, "text/vtt;charset=utf-8");
  };

  return (
    <section className="panel fade-up">
      <div className="panel-header">
        <div>
          <div className="eyebrow">
            <MessageSquareText size={13} />
            <span>{taskLabel}</span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 6, flexWrap: "wrap" }}>
            <span className="pill-badge cobalt">{lang}</span>
            {transcript.engine && (
              <span className="pill-badge">
                {transcript.engine === "groq" ? "Groq Whisper" : transcript.engine}
              </span>
            )}
            {transcript.word_count > 0 && (
              <span className="pill-badge mono">{transcript.word_count} words</span>
            )}
            {transcript.speaking_pace_wpm > 0 && (
              <span className="pill-badge mono">{transcript.speaking_pace_wpm} WPM</span>
            )}
            {transcript.diarized && (
              <span className="pill-badge emerald">{transcript.num_speakers} speakers diarized</span>
            )}
          </div>
        </div>

        {fullText && (
          <div className="no-print" style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            <button type="button" className="btn btn-sm" onClick={handleCopy}>
              {copied ? <Check size={13} color="#047857" /> : <Copy size={13} />}
              <span>{copied ? "Copied" : "Copy"}</span>
            </button>
            <button type="button" className="btn btn-sm" onClick={handleExportTxt}>
              <Download size={13} />
              <span>TXT</span>
            </button>
            <button type="button" className="btn btn-sm" onClick={handleExportSrt}>
              <span>SRT</span>
            </button>
            <button type="button" className="btn btn-sm" onClick={handleExportVtt}>
              <span>VTT</span>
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
                <div className="transcript-text" dir={dir}>
                  {seg.transcription?.trim() || (
                    <span style={{ color: "var(--ink-muted)", fontStyle: "italic" }}>[no speech detected]</span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      ) : fullText ? (
        <p className="transcript-text" dir={dir}>{fullText}</p>
      ) : (
        <p style={{ color: "var(--ink-muted)", fontSize: 13.5 }}>No speech content detected in recording.</p>
      )}
    </section>
  );
}
