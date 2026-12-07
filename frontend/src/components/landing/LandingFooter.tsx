import { type FC } from "react";
import { Link } from "react-router-dom";
import { Reveal } from "./Reveal";

const SOCIAL = [
  { name: "GitHub", href: "https://github.com" },
  { name: "Twitter", href: "https://x.com" },
  { name: "LinkedIn", href: "https://linkedin.com" },
];

const LEGAL = [
  { name: "Terms", href: "#" },
  { name: "Privacy", href: "#" },
  { name: "Cookies", href: "#" },
  { name: "Refunds", href: "#" },
  { name: "Research license", href: "#" },
  { name: "Acceptable use", href: "#" },
];

export const LandingFooter: FC = () => (
  <footer id="contact" className="bg-ink text-paper py-12 md:py-16">
    <div className="mx-auto max-w-7xl px-6">
      <Reveal>
        <div className="grid gap-8 md:grid-cols-[1fr_auto_auto_auto]">
          {/* Brand */}
          <div className="max-w-sm">
            <Link to="/" className="flex items-center gap-2.5" aria-label="Diagnexa home">
              <span className="flex h-8 w-8 items-center justify-center bg-paper text-ink">
                <svg viewBox="0 0 16 16" className="h-4 w-4" fill="none" aria-hidden="true">
                  <path d="M8 1v5M8 10v5M1 8h5M10 8h5" stroke="currentColor" strokeWidth="1.4" />
                  <circle cx="8" cy="8" r="2.4" stroke="currentColor" strokeWidth="1.4" />
                </svg>
              </span>
              <span className="font-display text-lg font-bold tracking-tight">Diagnexa</span>
            </Link>
            <p className="mt-4 text-sm leading-relaxed text-paper/50">
              Multi-Modal Medical Imaging AI · MSc-level research prototype · Not for clinical use.
            </p>
            <p className="mt-3 text-xs text-paper/40">support@diagnexa.ai</p>
          </div>

          {/* Social */}
          <nav aria-label="Social">
            <h4 className="mb-3 font-mono text-xs uppercase tracking-[0.25em] text-paper/50">Follow</h4>
            <div className="flex flex-wrap gap-2">
              {SOCIAL.map((s) => (
                <a
                  key={s.name}
                  href={s.href}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-sm text-paper/60 transition-colors hover:text-paper"
                >
                  {s.name}
                </a>
              ))}
            </div>
          </nav>

          {/* Legal */}
          <nav aria-label="Legal">
            <h4 className="mb-3 font-mono text-xs uppercase tracking-[0.25em] text-paper/50">Legal</h4>
            <div className="flex flex-col gap-1.5">
              {LEGAL.map((l) => (
                <a key={l.name} href={l.href} className="text-sm text-paper/60 transition-colors hover:text-paper">
                  {l.name}
                </a>
              ))}
            </div>
          </nav>

          {/* Console link */}
          <nav aria-label="Console">
            <h4 className="mb-3 font-mono text-xs uppercase tracking-[0.25em] text-paper/50">Console</h4>
            <Link
              to="/analyze"
              className="inline-flex items-center gap-2 text-sm font-medium text-paper/60 transition-colors hover:text-paper"
            >
              Open console
              <svg viewBox="0 0 12 12" className="h-3.5 w-3.5" fill="none" aria-hidden="true">
                <path d="M3 9L9 3M9 3H4.5M9 3V7.5" stroke="currentColor" strokeWidth="1.4" />
              </svg>
            </Link>
          </nav>
        </div>
      </Reveal>

      {/* Copyright */}
      <Reveal delay={80}>
        <div className="mt-12 flex flex-col items-center justify-between gap-4 border-t border-paper/10 pt-8 md:flex-row">
          <p className="text-xs text-paper/40">© {new Date().getFullYear()} Diagnexa. All rights reserved.</p>
          <p className="font-mono text-xs text-paper/30">v2.0 · Research prototype</p>
        </div>
      </Reveal>
    </div>
  </footer>
);
