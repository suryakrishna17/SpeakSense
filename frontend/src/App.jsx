import { useEffect, useState } from "react";
import { AlertCircle, Waves } from "lucide-react";

import Header from "./components/Header";
import AudioInput from "./components/AudioInput";
import DiagnosticHeader from "./components/DiagnosticHeader";
import { MfccChart, OverviewCharts } from "./components/AcousticCharts";
import ClinicalChecks from "./components/ClinicalChecks";
import ShapDrivers from "./components/ShapDrivers";
import TranscriptPanel from "./components/TranscriptPanel";
import FeatureExplorer from "./components/FeatureExplorer";
import CatalogueView from "./components/CatalogueView";
import CompareView from "./components/CompareView";
import HistoryView from "./components/HistoryView";

import {
  analyzeAudioFile,
  downloadPdfReport,
  fetchDemoSample,
  fetchHealth,
  transcribeAudioFile,
} from "./lib/api";
import {
  clearHistory,
  loadHistory,
  removeFromHistory,
  saveToHistory,
} from "./lib/storage";

const SUBTABS = [
  ["overview", "Overview"],
  ["clinical", "Clinical Checks"],
  ["drivers", "Model Drivers"],
  ["mfccs", "MFCC Timbre"],
  ["parameters", "All Parameters"],
];

export default function App() {
  const [view, setView] = useState("analyze");
  const [subtab, setSubtab] = useState("overview");

  // API health & capabilities
  const [apiStatus, setApiStatus] = useState("waking");
  const [caps, setCaps] = useState({});

  // Audio state
  const [file, setFile] = useState(null);
  const [audioURL, setAudioURL] = useState(null);
  const [demoLoading, setDemoLoading] = useState(false);

  // Results & async states
  const [result, setResult] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [transcript, setTranscript] = useState(null);
  const [transcribing, setTranscribing] = useState(false);
  const [language, setLanguage] = useState("kn");
  const [error, setError] = useState(null);

  // Local history
  const [history, setHistory] = useState(() => loadHistory());

  // Clean up object URLs on replacement/unmount
  useEffect(() => {
    return () => {
      if (audioURL) URL.revokeObjectURL(audioURL);
    };
  }, [audioURL]);

  // Health check with Render cold-start tolerance (retry once)
  useEffect(() => {
    let alive = true;
    const probe = async () => {
      try {
        const data = await fetchHealth(15000);
        if (!alive) return;
        setApiStatus("online");
        setCaps(data.capabilities || {});
      } catch {
        if (!alive) return;
        setApiStatus("waking");
        try {
          const retry = await fetchHealth(25000);
          if (!alive) return;
          setApiStatus("online");
          setCaps(retry.capabilities || {});
        } catch {
          if (alive) setApiStatus("offline");
        }
      }
    };
    probe();
    return () => {
      alive = false;
    };
  }, []);

  const handleSelectFile = (f) => {
    if (audioURL) URL.revokeObjectURL(audioURL);
    setFile(f);
    setAudioURL(URL.createObjectURL(f));
    setResult(null);
    setTranscript(null);
    setError(null);
  };

  const handleLoadDemo = async () => {
    setDemoLoading(true);
    setError(null);
    try {
      const demoFile = await fetchDemoSample();
      handleSelectFile(demoFile);
    } catch (err) {
      setError(err.message);
    } finally {
      setDemoLoading(false);
    }
  };

  const handleAnalyze = async () => {
    if (!file) return;
    setAnalyzing(true);
    setError(null);
    try {
      const data = await analyzeAudioFile(file);
      setResult(data);
      setSubtab("overview");
      setHistory(saveToHistory(data));
      setApiStatus("online");
    } catch (err) {
      setError(err.message);
    } finally {
      setAnalyzing(false);
    }
  };

  const handleTranscribe = async () => {
    if (!file) return;
    setTranscribing(true);
    setError(null);
    try {
      const data = await transcribeAudioFile(file, language);
      setTranscript(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setTranscribing(false);
    }
  };

  const handleDownloadPdf = async () => {
    if (!result) return;
    setExporting(true);
    setError(null);
    try {
      await downloadPdfReport({
        result,
        transcriptSegments: transcript?.segments || [],
        filename: file?.name || result.filename,
      });
    } catch (err) {
      setError(err.message);
    } finally {
      setExporting(false);
    }
  };

  const handleOpenHistory = (entry) => {
    setResult(entry.result);
    setTranscript(null);
    setSubtab("overview");
    setError(null);
    setView("analyze");
  };

  return (
    <div className="shell">
      <Header
        view={view}
        onNavigate={setView}
        apiStatus={apiStatus}
        historyCount={history.length}
      />

      <main>
        {view === "analyze" && (
          <div className="fade-up">
            {!result && (
              <section className="hero-intro">
                <div>
                  <div className="hero-eyebrow">Acoustic Screening &amp; Voice Telemetry</div>
                  <h1 className="hero-title">
                    Objective voice diagnostics, presented with clinical clarity.
                  </h1>
                  <p className="hero-subtitle">
                    Upload a recording, capture live microphone audio, or run the built-in sample to extract 75 Praat &amp; Librosa acoustic markers, interactive F0 pitch contours, multilingual transcripts, and a printable PDF summary.
                  </p>
                </div>
              </section>
            )}

            <div className="workspace-grid">
              <AudioInput
                file={file}
                audioURL={audioURL}
                onSelectFile={handleSelectFile}
                onLoadDemo={handleLoadDemo}
                demoLoading={demoLoading}
                demoAvailable={caps.demo_sample}
                onAnalyze={handleAnalyze}
                analyzing={analyzing}
                language={language}
                onLanguageChange={setLanguage}
                onTranscribe={handleTranscribe}
                transcribing={transcribing}
                transcriptionEnabled={caps.transcribe}
                transcriptionEngine={caps.transcription_engine}
                onError={setError}
              />

              <div className="stack-lg">
                {error && (
                  <div className="notice error fade-up" role="alert">
                    <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
                    <span>{error}</span>
                  </div>
                )}

                {result ? (
                  <div className="stack-lg fade-up">
                    <DiagnosticHeader
                      result={result}
                      onDownloadPdf={handleDownloadPdf}
                      exporting={exporting}
                    />

                    <div>
                      <div className="subtabs" role="tablist" aria-label="Analysis views">
                        {SUBTABS.map(([id, label]) => (
                          <button
                            key={id}
                            type="button"
                            role="tab"
                            aria-selected={subtab === id}
                            className={`subtab ${subtab === id ? "active" : ""}`}
                            onClick={() => setSubtab(id)}
                          >
                            {label}
                          </button>
                        ))}
                      </div>

                      <div style={{ marginTop: 20 }}>
                        {subtab === "overview" && <OverviewCharts result={result} />}
                        {subtab === "clinical" && (
                          <ClinicalChecks checks={result.explanation?.clinical?.clinical_checks || []} />
                        )}
                        {subtab === "drivers" && <ShapDrivers explanation={result.explanation || {}} />}
                        {subtab === "mfccs" && <MfccChart mfccs={result.mfccs || []} />}
                        {subtab === "parameters" && (
                          <FeatureExplorer
                            features={result.all_features || result.key_features || {}}
                            filename={result.filename || "analysis"}
                          />
                        )}
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className="panel empty-state">
                    <div className="empty-icon">
                      <Waves size={24} />
                    </div>
                    <h2 className="section-heading">Ready for acoustic screening</h2>
                    <p style={{ fontSize: 13.5, color: "var(--ink-muted)", maxWidth: 440 }}>
                      Select an audio file or click <strong>Try Sample</strong> on the left, then run acoustic screening to inspect pitch contours, perturbation checks, and all 75 voice parameters.
                    </p>
                  </div>
                )}

                <TranscriptPanel transcript={transcript} />
              </div>
            </div>
          </div>
        )}

        {view === "compare" && <CompareView history={history} />}
        {view === "catalogue" && <CatalogueView />}
        {view === "history" && (
          <HistoryView
            history={history}
            onOpen={handleOpenHistory}
            onDelete={(id) => setHistory(removeFromHistory(id))}
            onClear={() => setHistory(clearHistory())}
          />
        )}
      </main>

      <footer className="footer">
        <span>SpeakSense v2.0 — AI-assisted acoustic screening tool (not a clinical diagnosis).</span>
        <span className="mono">75 features · Praat + Librosa · FastAPI + React</span>
      </footer>
    </div>
  );
}
