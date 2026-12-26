export default function PageBand({ eyebrow, title, subtitle, meta, action }) {
  return (
    <section className="gm-band no-print" aria-label={title}>
      <div className="gm-band-glow" aria-hidden="true" />
      <div className="gm-band-inner">
        <div className="gm-band-copy">
          <div className="gm-hero-kicker mono">
            <span className="gm-kicker-dot" />
            <span>{eyebrow}</span>
          </div>
          <h1 className="gm-band-title">{title}</h1>
          {subtitle && <p className="gm-band-sub">{subtitle}</p>}
        </div>

        {(meta || action) && (
          <div className="gm-band-aside">
            {meta && <div className="gm-band-meta mono">{meta}</div>}
            {action}
          </div>
        )}
      </div>
    </section>
  );
}
