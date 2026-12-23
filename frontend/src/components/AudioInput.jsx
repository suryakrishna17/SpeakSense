import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  FileAudio2,
  Loader2,
  Mic,
  Play,
  Square,
  Upload,
  Sparkles,
} from "lucide-react";

function pickRecorderMime() {
  if (typeof MediaRecorder === "undefined") return "";
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/mp4",
    "audio/ogg;codecs=opus",
  ];
  return candidates.find((m) => MediaRecorder.isTypeSupported?.(m)) || "";
}

function extFromMime(mime = "") {
  if (mime.includes("mp4")) return "m4a";
  if (mime.includes("ogg")) return "ogg";
  if (mime.includes("wav")) return "wav";
  return "webm";
}

export default function AudioInput({
  file,
  audioURL,
  onSelectFile,
  onLoadDemo,
  demoLoading,
  demoAvailable,
  onAnalyze,
  analyzing,
  language,
  onLanguageChange,
  onTranscribe,
  transcribing,
  transcriptionEnabled,
  transcriptionEngine,
  onError,
}) {
  const [dragging, setDragging] = useState(false);
  const [recording, setRecording] = useState(false);
  const [recSeconds, setRecSeconds] = useState(0);
  const [micLevel, setMicLevel] = useState(0);

  const fileInputRef = useRef(null);
  const audioRef = useRef(null);
  const canvasRef = useRef(null);

  // Recording refs
  const mediaRecorderRef = useRef(null);
  const streamRef = useRef(null);
  const chunksRef = useRef([]);
  const recTimerRef = useRef(null);
  const micCtxRef = useRef(null);
  const micAnimRef = useRef(null);

  // Playback visualizer refs
  const playCtxRef = useRef(null);
  const playAnalyserRef = useRef(null);
  const playSourceRef = useRef(null);
  const playAnimRef = useRef(null);

  const stopPlaybackViz = useCallback(() => {
    if (playAnimRef.current) {
      cancelAnimationFrame(playAnimRef.current);
      playAnimRef.current = null;
    }
  }, []);

  const cleanupPlaybackCtx = useCallback(() => {
    stopPlaybackViz();
    if (playCtxRef.current) {
      playCtxRef.current.close().catch(() => {});
      playCtxRef.current = null;
      playAnalyserRef.current = null;
      playSourceRef.current = null;
    }
  }, [stopPlaybackViz]);

  const stopMicMeter = useCallback(() => {
    if (micAnimRef.current) {
      cancelAnimationFrame(micAnimRef.current);
      micAnimRef.current = null;
    }
    if (micCtxRef.current) {
      micCtxRef.current.close().catch(() => {});
      micCtxRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (recTimerRef.current) {
      clearInterval(recTimerRef.current);
      recTimerRef.current = null;
    }
    setMicLevel(0);
  }, []);

  useEffect(() => {
    return () => {
      cleanupPlaybackCtx();
      stopMicMeter();
    };
  }, [cleanupPlaybackCtx, stopMicMeter]);

  useEffect(() => {
    cleanupPlaybackCtx();
  }, [audioURL, cleanupPlaybackCtx]);

  const handleFilePick = (f) => {
    if (!f) return;
    onSelectFile(f);
  };

  const onDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files?.[0];
    if (f) handleFilePick(f);
  };

  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      const mimeType = pickRecorderMime();
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      chunksRef.current = [];
      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) chunksRef.current.push(e.data);
      };
      recorder.onstop = () => {
        const actualMime = recorder.mimeType || mimeType || "audio/webm";
        const ext = extFromMime(actualMime);
        const blob = new Blob(chunksRef.current, { type: actualMime });
        const recorded = new File([blob], `live_recording.${ext}`, { type: actualMime });
        stopMicMeter();
        setRecording(false);
        setRecSeconds(0);
        if (blob.size > 0) onSelectFile(recorded);
      };

      // Live mic level bar
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) {
        const ctx = new AudioCtx();
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 256;
        const src = ctx.createMediaStreamSource(stream);
        src.connect(analyser);
        micCtxRef.current = ctx;
        const buf = new Uint8Array(analyser.frequencyBinCount);
        const tick = () => {
          analyser.getByteTimeDomainData(buf);
          let sum = 0;
          for (let i = 0; i < buf.length; i++) {
            const v = (buf[i] - 128) / 128;
            sum += v * v;
          }
          const rms = Math.sqrt(sum / buf.length);
          setMicLevel(Math.min(100, Math.round(rms * 280)));
          micAnimRef.current = requestAnimationFrame(tick);
        };
        tick();
      }

      recorder.start();
      mediaRecorderRef.current = recorder;
      setRecording(true);
      setRecSeconds(0);
      recTimerRef.current = setInterval(() => setRecSeconds((s) => s + 1), 1000);
    } catch {
      stopMicMeter();
      onError?.("Microphone access was denied. Please allow mic permission or upload an audio file.");
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
  };

  const handlePlay = () => {
    const audioEl = audioRef.current;
    const canvas = canvasRef.current;
    if (!audioEl || !canvas) return;

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;

    if (!playCtxRef.current) {
      const ctx = new AudioCtx();
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 128;
      const source = ctx.createMediaElementSource(audioEl);
      source.connect(analyser);
      analyser.connect(ctx.destination);
      playCtxRef.current = ctx;
      playAnalyserRef.current = analyser;
      playSourceRef.current = source;
    }

    if (playCtxRef.current.state === "suspended") {
      playCtxRef.current.resume().catch(() => {});
    }

    // Retina-crisp canvas sizing
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = Math.max(1, Math.round(rect.width * dpr));
    canvas.height = Math.max(1, Math.round(rect.height * dpr));
    const ctx2d = canvas.getContext("2d");
    ctx2d.scale(dpr, dpr);

    const analyser = playAnalyserRef.current;
    const data = new Uint8Array(analyser.frequencyBinCount);
    const w = rect.width;
    const h = rect.height;

    const draw = () => {
      playAnimRef.current = requestAnimationFrame(draw);
      analyser.getByteFrequencyData(data);
      ctx2d.clearRect(0, 0, w, h);

      const bars = Math.min(48, data.length);
      const gap = 2;
      const barW = Math.max(2, (w - gap * (bars - 1)) / bars);
      for (let i = 0; i < bars; i++) {
        const pct = data[i] / 255;
        const bh = Math.max(2, pct * (h - 4));
        ctx2d.fillStyle = pct > 0.55 ? "#1e40af" : "#646c76";
        ctx2d.globalAlpha = 0.25 + pct * 0.75;
        ctx2d.beginPath();
        ctx2d.roundRect(i * (barW + gap), h - bh, barW, bh, 2);
        ctx2d.fill();
      }
      ctx2d.globalAlpha = 1;
    };

    stopPlaybackViz();
    draw();
  };

  const formatTimer = (sec) => {
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  };

  const languages = [
    ["kn", "KN"],
    ["en", "EN"],
    ["hi", "HI"],
    ["ta", "TA"],
    ["te", "TE"],
    ["auto", "Auto"],
  ];

  return (
    <div className="stack">
      {/* Source Input Card */}
      <section className="panel panel-tight stack">
        <div className="eyebrow">
          <Upload size={13} />
          <span>Audio Input</span>
        </div>

        <div
          role="button"
          tabIndex={0}
          aria-label="Upload audio recording"
          className={`dropzone ${dragging ? "dragging" : ""}`}
          onDrop={onDrop}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onClick={() => fileInputRef.current?.click()}
          onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && fileInputRef.current?.click()}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="audio/*,.wav,.mp3,.m4a,.webm,.ogg,.flac,.aac"
            style={{ display: "none" }}
            onChange={(e) => handleFilePick(e.target.files?.[0])}
          />
          <div className="dropzone-icon">
            {file ? <FileAudio2 size={20} color="#1e40af" /> : <Upload size={18} />}
          </div>
          <div className="dropzone-title">
            {file ? file.name : "Drop audio file or click to browse"}
          </div>
          <div className="dropzone-hint">
            {file
              ? `${(file.size / 1024).toFixed(0)} KB · Ready for normalization`
              : "WAV, MP3, M4A, WebM, OGG, FLAC (up to 25 MB)"}
          </div>
        </div>

        <div className="input-actions">
          <button
            type="button"
            className={`btn ${recording ? "btn-danger" : ""}`}
            onClick={recording ? stopRecording : startRecording}
          >
            {recording ? <Square size={14} fill="currentColor" /> : <Mic size={15} />}
            <span>{recording ? `Stop (${formatTimer(recSeconds)})` : "Record Mic"}</span>
          </button>

          <button
            type="button"
            className="btn"
            onClick={onLoadDemo}
            disabled={demoLoading || demoAvailable === false}
            title="Load built-in clinical sample audio"
          >
            {demoLoading ? <Loader2 size={14} className="spin" /> : <Play size={14} />}
            <span>Try Sample</span>
          </button>
        </div>

        {recording && (
          <div className="rec-meter-wrap" role="status" aria-live="polite">
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, color: "#b91c1c", fontWeight: 600 }}>
              <span>Recording live microphone…</span>
              <span className="mono">{formatTimer(recSeconds)}</span>
            </div>
            <div className="rec-meter-track">
              <div className="rec-meter-fill" style={{ width: `${Math.max(4, micLevel)}%` }} />
            </div>
          </div>
        )}

        {audioURL && !recording && (
          <div className="audio-player-box">
            <canvas ref={canvasRef} className="spectrum-canvas" aria-hidden="true" />
            <audio
              ref={audioRef}
              src={audioURL}
              controls
              onPlay={handlePlay}
              onPause={stopPlaybackViz}
              onEnded={stopPlaybackViz}
            />
          </div>
        )}
      </section>

      {/* Run Pipeline Card */}
      <section className="panel panel-tight stack">
        <div className="eyebrow">
          <Activity size={13} />
          <span>Analysis Controls</span>
        </div>

        <button
          type="button"
          className="btn btn-primary btn-full"
          disabled={!file || analyzing}
          onClick={onAnalyze}
        >
          {analyzing ? (
            <>
              <Loader2 size={16} className="spin" />
              <span>Extracting 75 parameters…</span>
            </>
          ) : (
            <>
              <Activity size={16} />
              <span>Run Acoustic Screening</span>
            </>
          )}
        </button>

        <div style={{ borderTop: "1px solid var(--rule)", paddingTop: 14 }} className="stack">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <span style={{ fontSize: 11.5, fontWeight: 600, color: "var(--ink-muted)", textTransform: "uppercase", letterSpacing: "0.06em" }}>
              Transcript Language
            </span>
            <div className="lang-group" role="radiogroup" aria-label="Transcription language">
              {languages.map(([code, lbl]) => (
                <button
                  key={code}
                  type="button"
                  className={`lang-btn ${language === code ? "active" : ""}`}
                  onClick={() => onLanguageChange(code)}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          <button
            type="button"
            className="btn btn-full"
            disabled={!file || transcribing || transcriptionEnabled === false}
            onClick={onTranscribe}
          >
            {transcribing ? (
              <>
                <Loader2 size={15} className="spin" />
                <span>Transcribing speech…</span>
              </>
            ) : (
              <>
                <Sparkles size={15} color="#1e40af" />
                <span>Transcribe Audio</span>
              </>
            )}
          </button>

          {transcriptionEnabled === false && (
            <div style={{ fontSize: 11.5, color: "var(--ink-muted)", lineHeight: 1.4 }}>
              Set <span className="mono">GROQ_API_KEY</span> on Render to enable zero-RAM Whisper transcription.
            </div>
          )}
          {transcriptionEngine && (
            <div style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
              Engine: <span className="mono">{transcriptionEngine === "groq" ? "Groq Whisper API" : "Local faster-whisper"}</span>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
