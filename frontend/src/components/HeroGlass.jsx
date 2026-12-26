import { useRef, useState } from "react";
import { ArrowRight } from "lucide-react";

const WAVE_HEIGHTS = [24, 46, 72, 38, 86, 60, 100, 52, 78, 34, 68, 92, 48, 62, 30, 54];

export default function HeroGlass({ featureCount = 86, apiStatus, onStart, onTrySample }) {
  const cardWrapRef = useRef(null);
  const [tilt, setTilt] = useState({ rx: 14, ry: -10, shine: 32, active: false });

  const handleMove = (e) => {
    const el = cardWrapRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const px = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const py = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    setTilt({
      rx: (0.5 - py) * 26,
      ry: (px - 0.5) * 30,
      shine: px * 100,
      active: true,
    });
  };

  const handleLeave = () => {
    setTilt({ rx: 14, ry: -10, shine: 32, active: false });
  };

  return (
    <section className="gm-hero" aria-label="SpeakSense Hero">
      <div className="gm-hero-glow gm-hero-glow-main" aria-hidden="true" />
      <div className="gm-hero-glow gm-hero-glow-left" aria-hidden="true" />

      <div className="gm-hero-inner">
        {/* Left: Editorial uppercase Fahkwang stack */}
        <div className="gm-hero-copy">
          <h1 className="gm-hero-title">
            <span className="gm-title-row">
              <svg className="gm-sparkle" viewBox="0 0 40 40" fill="none" aria-hidden="true">
                <path
                  d="M20 2C21.5 13 27 18.5 38 20C27 21.5 21.5 27 20 38C18.5 27 13 21.5 2 20C13 18.5 18.5 13 20 2Z"
                  fill="#DEF141"
                />
              </svg>
              <span>SPEAKSENSE</span>
            </span>
            <span className="gm-title-row">ACOUSTIC</span>
            <span className="gm-title-row">DIAGNOSTICS</span>
          </h1>

          <p className="gm-hero-sub">
            Language-agnostic clinical voice screening with {featureCount} Praat &amp; DSP biomarkers,
            live signal quality gating, and 99+ language Whisper intelligence.
          </p>

          <div className="gm-hero-ctas">
            <button type="button" className="gm-split-btn" onClick={onStart}>
              <span className="gm-split-btn-label">START SCREENING</span>
              <span className="gm-split-btn-icon" aria-hidden="true">
                <ArrowRight size={16} strokeWidth={2.2} />
              </span>
            </button>

            <button type="button" className="gm-ghost-link" onClick={onTrySample}>
              Try 30s Demo Sample
            </button>
          </div>
        </div>

        {/* Right: Floating iridescent liquid-chrome orb + 3D-tilting frosted glass diagnostic card */}
        <div
          className="gm-hero-stage"
          ref={cardWrapRef}
          onMouseMove={handleMove}
          onMouseLeave={handleLeave}
        >
          <img
            src="/hero-orb.jpg"
            alt=""
            className="gm-hero-orb"
            aria-hidden="true"
            decoding="async"
          />

          <div
            className={`gm-glass-card ${tilt.active ? "is-tilting" : ""}`}
            style={{
              transform: `perspective(1100px) rotateX(${tilt.rx.toFixed(1)}deg) rotateY(${tilt.ry.toFixed(1)}deg) rotateZ(-6deg)`,
            }}
          >
            <div
              className="gm-glass-shine"
              style={{
                background: `linear-gradient(112deg, transparent ${tilt.shine - 28}%, rgba(255,255,255,0.28) ${tilt.shine}%, transparent ${tilt.shine + 26}%)`,
              }}
              aria-hidden="true"
            />

            <div className="gm-card-top">
              <span className="gm-card-brand">SPEAKSENSE</span>
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path
                  d="M12 1v22M1 12h22M12 6.5c1.5 3 2.5 4 5.5 5.5-3 1.5-4 2.5-5.5 5.5-1.5-3-2.5-4-5.5-5.5 3-1.5 4-2.5 5.5-5.5Z"
                  stroke="rgba(255,255,255,0.72)"
                  strokeWidth="1.15"
                />
              </svg>
            </div>

            <div className="gm-card-wave" aria-hidden="true">
              {WAVE_HEIGHTS.map((h, i) => (
                <span key={i} style={{ height: `${h}%` }} />
              ))}
            </div>

            <div className="gm-card-bottom">
              <div className="gm-card-serial mono">
                {String(featureCount).padStart(2, "0")} FEAT &nbsp; 99+ LANG &nbsp; {apiStatus === "online" ? "LIVE" : "INIT"}
              </div>
              {/* Crisp wireframe acoustic chip mark */}
              <svg className="gm-chip" width="38" height="28" viewBox="0 0 38 28" fill="none" aria-hidden="true">
                <rect x="1" y="1" width="36" height="26" rx="5" stroke="rgba(255,255,255,0.62)" strokeWidth="1.2" />
                <path d="M1 10h11M1 18h11M26 10h11M26 18h11M12 1v26M26 1v26M12 14h14" stroke="rgba(255,255,255,0.45)" strokeWidth="1.1" />
              </svg>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
