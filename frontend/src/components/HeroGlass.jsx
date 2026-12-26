import { useRef, useState } from "react";
import { ArrowRight, Mic } from "lucide-react";

const WAVE_BARS = [
  { h: 22, d: 0.0 }, { h: 42, d: 0.12 }, { h: 68, d: 0.24 }, { h: 36, d: 0.36 },
  { h: 88, d: 0.48 }, { h: 60, d: 0.6 }, { h: 100, d: 0.72 }, { h: 52, d: 0.84 },
  { h: 78, d: 0.96 }, { h: 38, d: 0.3 }, { h: 70, d: 0.42 }, { h: 92, d: 0.54 },
  { h: 46, d: 0.66 }, { h: 64, d: 0.18 }, { h: 32, d: 0.4 }, { h: 54, d: 0.26 },
  { h: 74, d: 0.58 }, { h: 28, d: 0.76 },
];

export default function HeroGlass({ featureCount = 86, apiStatus, onStart, onTrySample }) {
  const cardWrapRef = useRef(null);
  const [tilt, setTilt] = useState({ rx: 10, ry: -8, shine: 35, active: false });

  const handleMove = (e) => {
    const el = cardWrapRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const px = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const py = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    setTilt({
      rx: (0.5 - py) * 20,
      ry: (px - 0.5) * 24,
      shine: px * 100,
      active: true,
    });
  };

  const handleLeave = () => {
    setTilt({ rx: 10, ry: -8, shine: 35, active: false });
  };

  return (
    <section className="gm-hero" aria-label="SpeakSense Voice Lab Hero">
      <div className="gm-hero-glow gm-hero-glow-main" aria-hidden="true" />
      <div className="gm-hero-glow gm-hero-glow-left" aria-hidden="true" />

      <div className="gm-hero-inner">
        <div className="gm-hero-copy">
          <div className="gm-hero-kicker mono">
            <span className="gm-kicker-dot" />
            <span>BIOACOUSTIC SCREENING &amp; MULTILINGUAL SPEECH AI</span>
          </div>

          <h1 className="gm-hero-title">
            <span className="gm-title-row">
              <svg className="gm-wave-mark" viewBox="0 0 36 28" fill="none" aria-hidden="true">
                <rect x="2" y="10" width="3.5" height="8" rx="1.75" fill="#2DD4BF" />
                <rect x="9" y="5" width="3.5" height="18" rx="1.75" fill="#2DD4BF" />
                <rect x="16" y="1" width="3.5" height="26" rx="1.75" fill="#38BDF8" />
                <rect x="23" y="6" width="3.5" height="16" rx="1.75" fill="#2DD4BF" />
                <rect x="30" y="10" width="3.5" height="8" rx="1.75" fill="#5EEAD4" />
              </svg>
              <span>SPEAKSENSE</span>
            </span>
            <span className="gm-title-row">CLINICAL</span>
            <span className="gm-title-row">VOICE LAB</span>
          </h1>

          <p className="gm-hero-sub">
            Precision vocal-tract analysis across every spoken language. Extract {featureCount} Praat &amp; DSP
            biomarkers, verify microphone signal quality, and transcribe or translate 99+ languages in one studio.
          </p>

          <div className="gm-hero-ctas">
            <button type="button" className="gm-split-btn" onClick={onStart}>
              <span className="gm-split-btn-label">START SCREENING</span>
              <span className="gm-split-btn-icon" aria-hidden="true">
                <ArrowRight size={16} strokeWidth={2.2} />
              </span>
            </button>

            <button type="button" className="gm-ghost-link" onClick={onTrySample}>
              Load 30s Demo Sample
            </button>
          </div>
        </div>

        {/* Right: Floating 3D Acoustic Glass Wave Sculpture + Interactive Frosted Voice Telemetry Panel */}
        <div
          className="gm-hero-stage"
          ref={cardWrapRef}
          onMouseMove={handleMove}
          onMouseLeave={handleLeave}
        >
          <img
            src="/hero-wave.jpg"
            alt=""
            className="gm-hero-orb"
            aria-hidden="true"
            decoding="async"
          />

          <div
            className={`gm-glass-card ${tilt.active ? "is-tilting" : ""}`}
            style={{
              transform: `perspective(1100px) rotateX(${tilt.rx.toFixed(1)}deg) rotateY(${tilt.ry.toFixed(1)}deg) rotateZ(-3deg)`,
            }}
          >
            <div
              className="gm-glass-shine"
              style={{
                background: `linear-gradient(112deg, transparent ${tilt.shine - 28}%, rgba(255,255,255,0.22) ${tilt.shine}%, transparent ${tilt.shine + 26}%)`,
              }}
              aria-hidden="true"
            />

            <div className="gm-card-top">
              <div className="gm-card-brand-wrap">
                <span className="gm-live-dot" />
                <span className="gm-card-brand">VOICE TELEMETRY</span>
              </div>
              <span className="gm-card-status mono">
                {apiStatus === "online" ? "ENGINE READY" : "STANDBY"}
              </span>
            </div>

            <div className="gm-card-wave" aria-hidden="true">
              {WAVE_BARS.map((bar, i) => (
                <span
                  key={i}
                  style={{
                    height: `${bar.h}%`,
                    animationDelay: `${bar.d}s`,
                  }}
                />
              ))}
            </div>

            <div className="gm-card-metrics mono">
              <div>
                <span className="gm-cm-label">FEATURES</span>
                <span className="gm-cm-val">{featureCount}</span>
              </div>
              <div>
                <span className="gm-cm-label">PITCH BAND</span>
                <span className="gm-cm-val">50–500 Hz</span>
              </div>
              <div>
                <span className="gm-cm-label">LANGUAGES</span>
                <span className="gm-cm-val">99+</span>
              </div>
              <div className="gm-cm-mic" aria-hidden="true">
                <Mic size={16} strokeWidth={2} />
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
