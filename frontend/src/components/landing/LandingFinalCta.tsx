import { type FC } from "react";
import { Link } from "react-router-dom";
import { Reveal } from "./Reveal";

export const LandingFinalCta: FC = () => (
  <section id="final-cta" className="grid-paper border-b border-ink/10 py-20 md:py-28">
    <div className="mx-auto max-w-7xl px-6 text-center text-paper">
      <Reveal>
        <h2 className="font-display mx-auto max-w-2xl text-4xl font-bold tracking-tighter sm:text-5xl md:text-6xl">
          Drop a scan in. <span className="text-outline-light">See where it decides</span>.
        </h2>
      </Reveal>

      <Reveal delay={80}>
        <p className="mx-auto mt-6 max-w-lg text-lg leading-relaxed text-paper/60">
          Seven domains. One contract. Zero configuration.
        </p>
      </Reveal>

      <Reveal delay={160}>
        <div className="mt-10 flex flex-wrap items-center justify-center gap-4">
          <Link
            to="/analyze"
            className="inline-flex items-center gap-2 rounded-full bg-paper px-7 py-3.5 text-sm font-semibold text-ink transition-transform hover:-translate-y-0.5"
          >
            Start creating
            <svg viewBox="0 0 12 12" className="h-3.5 w-3.5" fill="none" aria-hidden="true">
              <path d="M3 9L9 3M9 3H4.5M9 3V7.5" stroke="currentColor" strokeWidth="1.4" />
            </svg>
          </Link>
          <a
            href="#domains"
            className="inline-flex items-center gap-2 rounded-full border border-paper/30 px-7 py-3.5 text-sm font-semibold text-paper transition-colors hover:bg-paper hover:text-ink"
          >
            Explore domains
          </a>
        </div>
      </Reveal>
    </div>
  </section>
);
