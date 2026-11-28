/** Line drawing of the pipeline: job posting -> monitor -> tailored PDF. */
export function HeroArt() {
  return (
    <svg className="hero-art" viewBox="0 0 420 260" role="img" aria-label="A job posting goes into a computer and comes out as a resume PDF">
      <g fill="none" stroke="currentColor" strokeWidth="5" strokeLinecap="round" strokeLinejoin="round">
        {/* job posting */}
        <g transform="rotate(-6 70 120)">
          <rect x="20" y="50" width="100" height="130" rx="4" fill="var(--paper)" />
          <path d="M38 76h64M38 96h48M38 116h64M38 136h40M38 156h56" strokeWidth="4" />
          <path d="M38 76h18" strokeWidth="9" />
        </g>
        {/* arrow in */}
        <path d="M128 120h28m-10-10 10 10-10 10" />
        {/* monitor */}
        <rect x="166" y="54" width="116" height="92" rx="8" fill="var(--paper)" />
        <rect x="180" y="68" width="88" height="64" rx="3" fill="var(--ink)" />
        <path d="M194 90l10 9-10 9M212 110h22" stroke="var(--paper)" strokeWidth="5" />
        <path d="M210 146v18M238 146v18M194 168h60" />
        {/* arrow out */}
        <path d="M292 120h28m-10-10 10 10-10 10" />
        {/* pdf */}
        <g transform="rotate(5 370 120)">
          <path d="M330 50h58l22 22v108h-80z" fill="var(--paper)" />
          <path d="M388 50v22h22" />
          <path d="M344 92h50M344 110h40M344 128h50M344 146h32" strokeWidth="4" />
          <rect x="342" y="158" width="44" height="18" rx="3" fill="var(--ink)" stroke="none" />
          <text x="364" y="172" textAnchor="middle" fill="var(--paper)" stroke="none" fontSize="13" fontWeight="700" fontFamily="var(--font-mono)">
            PDF
          </text>
        </g>
        {/* sparkles of activity */}
        <path d="M224 30v-14M206 36l-8-10M242 36l8-10" strokeWidth="4" />
        <circle cx="70" cy="218" r="6" />
        <circle cx="96" cy="228" r="4" />
        <circle cx="372" cy="214" r="5" />
      </g>
    </svg>
  );
}
