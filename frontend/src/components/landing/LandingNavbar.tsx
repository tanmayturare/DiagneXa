import { type FC, useEffect, useState } from "react";
import { Link } from "react-router-dom";

const LINKS = [
  { href: "#domains", label: "Domains" },
  { href: "#pipeline", label: "How it works" },
  { href: "#api", label: "API" },
  { href: "#safety", label: "Safety" },
  { href: "#contact", label: "Contact" },
];

export const LandingNavbar: FC = () => {
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 12);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  return (
    <header
      className={`fixed inset-x-0 top-0 z-50 transition-colors duration-300 ${
        scrolled ? "bg-paper/90 backdrop-blur-md border-b border-ink/10" : "bg-transparent border-b border-transparent"
      }`}
    >
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-6">
        {/* Brand */}
        <a href="#top" className="flex items-center gap-2.5" aria-label="Diagnexa home">
          <span className="flex h-8 w-8 items-center justify-center bg-ink text-paper">
            {/* Crosshair mark */}
            <svg viewBox="0 0 16 16" className="h-4 w-4" fill="none" aria-hidden="true">
              <path d="M8 1v5M8 10v5M1 8h5M10 8h5" stroke="currentColor" strokeWidth="1.4" />
              <circle cx="8" cy="8" r="2.4" stroke="currentColor" strokeWidth="1.4" />
            </svg>
          </span>
          <span className="font-display text-lg font-bold tracking-tight">Diagnexa</span>
        </a>

        {/* Desktop links */}
        <nav className="hidden items-center gap-7 md:flex" aria-label="Primary">
          {LINKS.map((l) => (
            <a key={l.href} href={l.href} className="text-sm text-ink-700 transition-colors hover:text-ink">
              {l.label}
            </a>
          ))}
        </nav>

        {/* CTA */}
        <div className="flex items-center gap-3">
          <a href="#contact" className="hidden text-sm text-ink-500 transition-colors hover:text-ink sm:block">
            Research
          </a>
          <Link
            to="/analyze"
            className="inline-flex items-center gap-2 rounded-full bg-ink px-4 py-2 text-sm font-medium text-paper transition-transform hover:-translate-y-px"
          >
            Open Diagnexa
            <svg viewBox="0 0 12 12" className="h-3 w-3" fill="none" aria-hidden="true">
              <path d="M3 9L9 3M9 3H4.5M9 3V7.5" stroke="currentColor" strokeWidth="1.4" />
            </svg>
          </Link>
        </div>
      </div>
    </header>
  );
};
