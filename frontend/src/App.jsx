import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { AlertCircle, Loader2, Waves } from "lucide-react";

import Header from "./components/Header";
import HeroGlass from "./components/HeroGlass";
import AudioInput from "./components/AudioInput";
import DiagnosticHeader from "./components/DiagnosticHeader";
import ClinicalChecks from "./components/ClinicalChecks";
import TranscriptPanel from "./components/TranscriptPanel";
import FeatureExplorer from "./components/FeatureExplorer";

// Code-split all chart & secondary views so mobile initial load skips Recharts completely
const OverviewCharts = lazy(() =>
  import("./components/AcousticCharts").then((m) => ({ default: m.OverviewCharts }))
);
const MfccChart = lazy(() =>
  import("./components/AcousticCharts").then((m) => ({ default: m.MfccChart }))
);
const ShapDrivers = lazy(() => import("./components/ShapDrivers"));
const CatalogueView = lazy(() => import("./components/CatalogueView"));
const ModelsView = lazy(() => import("./components/ModelsView"));
const CompareView = lazy(() => import("./components/CompareView"));
const HistoryView = lazy(() => import("./components/HistoryView"));

import {
  analyzeAudioFile,
  downloadJsonFile,
  downloadPdfReport,
  fetchDemoSample,
  fetchHealth,
  transcribeAudioFile,
  translateAudioFile,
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

function TabFallback() {
  return (
    <div className="panel empty-state" style={{ padding: "36px 20px" }}>
      <Loader2 size={20} className="spin" color="#646c76" />
      <span style={{ fontSize: 13, color: "var(--ink-muted)" }}>Loading view…</span>
    </div>
  );
}

export default function App() {
  const [view, setView] = useState("analyze");
  const [subtab, setSubtab] = useState("overview");

  const [apiStatus, setApiStatus] = useState("waking");
  const [caps, setCaps] = useState({});
  const [featureCount, setFeatureCount] = useState(86);

  const [file, setFile] = useState(null);
  const [audioURL, setAudioURL] = useState(null);
  const [demoLoading, setDemoLoading] = useState(false);

  const [result, setResult] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [transcript, setTranscript] = useState(null);
  const [transcribing, setTranscribing] = useState(false);
  const [translating, setTranslating] = useState(false);
  const [language, setLanguage] = useState("auto");
  const [error, setError] = useState(null);

  const [history, setHistory] = useState(() => loadHistory());
  const resultsRef = useRef(null);
  const workbenchRef = useRef(null);

  const scrollToWorkbench = () => {
    workbenchRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  useEffect(() => {
    return () => {
      if (audioURL) URL.revokeObjectURL(audioURL);
    };
  }, [audioURL]);

  useEffect(() => {
    let alive = true;
    const timeouts = [15000, 30000, 35000];
    const probe = async () => {
      for (let i = 0; i < timeouts.length; i++) {
        try {
          const data = await fetchHealth(timeouts[i]);
          if (!alive) return;
          setApiStatus("online");
          setCaps(data.capabilities || {});
          if (data.total_features) setFeatureCount(data.total_features);
          return;
        } catch {
          if (!alive) return;
          setApiStatus("waking");
        }
      }
      if (alive) setApiStatus("offline");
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
      if (window.innerWidth < 1024) {
        setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 80);
      }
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

  const handleTranslate = async () => {
    if (!file) return;
    setTranslating(true);
    setError(null);
    try {
      const data = await translateAudioFile(file);
      setTranscript(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setTranslating(false);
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

  const handleDownloadJson = () => {
    if (!result) return;
    const base = (file?.name || result.filename || "analysis").replace(/\.[^/.]+$/, "");
    downloadJsonFile({ ...result, transcript: transcript || null }, `SpeakSense_${base}.json`);
  };

  const handleOpenHistory = (entry) => {
    setResult(entry.result);
    setTranscript(null);
    setSubtab("overview");
    setError(null);
    setView("analyze");
  };

  const handleLoadDemoAndScroll = async () => {
    await handleLoadDemo();
    scrollToWorkbench();
  };

  return (
    <div className="gm-app">
      {/* Subtle global tactile film grain */}
      <div className="gm-noise" aria-hidden="true" />

      <div className="no-print">
        <Header
          view={view}
          onNavigate={setView}
          apiStatus={apiStatus}
          historyCount={history.length}
          darkSurface={view === "analyze" && !result}
        />
      </div>

      {/* ACT 1: Dramatic Dark Glassmorphism Hero (shown on main analyze landing) */}
      {view === "analyze" && !result && (
        <div className="no-print">
          <HeroGlass
            featureCount={featureCount}
            apiStatus={apiStatus}
            onStart={scrollToWorkbench}
            onTrySample={handleLoadDemoAndScroll}
          />
        </div>
      )}

      {/* ACT 2: Cool Mist-Slate Clinical Workbench (#EEF3F5 + aqua bloom + #0F766E clinical teal) */}
      <div className="gm-workbench" ref={workbenchRef}>
        <div className="shell">
          <main>
            {view === "analyze" && (
              <div className="fade-up">
                {!result && (
                  <section className="hero-intro">
                    <div>
                      <div className="hero-eyebrow">Live Screening Workbench</div>
                      <h2 className="hero-title">
                        Objective Voice Diagnostics
                      </h2>
                      <p className="hero-subtitle">
                        Upload or record speech in any language to extract {featureCount} Praat &amp; DSP biomarkers,
                        signal quality gating, interactive F0 contours, and 99+ language Whisper transcripts.
                      </p>
                    </div>
                  </section>
                )}

            <div className="workspace-grid">
              <div className="no-print">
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
                  supportedLanguages={caps.transcription_languages}
                  onTranscribe={handleTranscribe}
                  transcribing={transcribing}
                  onTranslate={handleTranslate}
                  translating={translating}
                  transcriptionEnabled={caps.transcribe}
                  translateEnabled={caps.translate}
                  transcriptionEngine={caps.transcription_engine}
                  featureCount={featureCount}
                  onError={setError}
                />
              </div>

              <div className="stack-lg print-full" ref={resultsRef}>
                {error && (
                  <div className="notice error fade-up no-print" role="alert">
                    <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 1 }} />
                    <span>{error}</span>
                  </div>
                )}

                {result ? (
                  <div className="stack-lg fade-up">
                    <DiagnosticHeader
                      result={result}
                      onDownloadPdf={handleDownloadPdf}
                      onPrintReport={() => window.print()}
                      onDownloadJson={handleDownloadJson}
                      exporting={exporting}
                    />

                    <div>
                      <div className="subtabs no-print" role="tablist" aria-label="Analysis views">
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
                        {subtab === "overview" && (
                          <Suspense fallback={<TabFallback />}>
                            <OverviewCharts result={result} />
                          </Suspense>
                        )}
                        {subtab === "clinical" && (
                          <ClinicalChecks checks={result.explanation?.clinical?.clinical_checks || []} />
                        )}
                        {subtab === "drivers" && (
                          <Suspense fallback={<TabFallback />}>
                            <ShapDrivers explanation={result.explanation || {}} />
                          </Suspense>
                        )}
                        {subtab === "mfccs" && (
                          <Suspense fallback={<TabFallback />}>
                            <MfccChart mfccs={result.mfccs || []} />
                          </Suspense>
                        )}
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
                    <h2 className="section-heading">Ready for universal acoustic screening</h2>
                    <p style={{ fontSize: 13.5, color: "var(--ink-muted)", maxWidth: 460 }}>
                      Select any audio clip (or click <strong>Try Sample</strong>) to analyze pitch stability, true dB shimmer, HNR clarity, SNR signal quality, syllable rate, and all {featureCount} acoustic parameters — then transcribe or translate across 99+ languages.
                    </p>
                    <div className="empty-highlights">
                      <div className="empty-highlight-item">
                        <div className="empty-highlight-value">{featureCount}</div>
                        <div className="empty-highlight-label">Praat &amp; DSP biomarkers</div>
                      </div>
                      <div className="empty-highlight-item">
                        <div className="empty-highlight-value">99+</div>
                        <div className="empty-highlight-label">Languages &amp; EN translate</div>
                      </div>
                      <div className="empty-highlight-item">
                        <div className="empty-highlight-value">&lt;1s</div>
                        <div className="empty-highlight-label">Local DSP extraction</div>
                      </div>
                    </div>
                  </div>
                )}

                <TranscriptPanel transcript={transcript} />
              </div>
            </div>
          </div>
        )}

        {view === "compare" && (
          <Suspense fallback={<TabFallback />}>
            <CompareView history={history} />
          </Suspense>
        )}
        {view === "models" && (
          <Suspense fallback={<TabFallback />}>
            <ModelsView />
          </Suspense>
        )}
        {view === "catalogue" && (
          <Suspense fallback={<TabFallback />}>
            <CatalogueView />
          </Suspense>
        )}
        {view === "history" && (
          <Suspense fallback={<TabFallback />}>
            <HistoryView
              history={history}
              onOpen={handleOpenHistory}
              onDelete={(id) => setHistory(removeFromHistory(id))}
              onClear={() => setHistory(clearHistory())}
            />
          </Suspense>
        )}
      </main>

      <footer className="footer">
        <span>SpeakSense v3.0 — AI-assisted universal acoustic screening tool (not a clinical diagnosis).</span>
        <span className="mono">{featureCount} features · 99+ languages · Praat + Whisper</span>
      </footer>
        </div>
      </div>
    </div>
  );
}
