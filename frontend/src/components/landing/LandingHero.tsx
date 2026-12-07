import { type FC } from "react";
import { Link } from "react-router-dom";
import { Reveal } from "./Reveal";

export const LandingHero: FC = () => (
  <section id="top" className="relative overflow-hidden border-b border-ink/10 pt-28 pb-20 md:pt-36 md:pb-28">
    <div className="mx-auto max-w-7xl px-6">
      <Reveal>
        <div className="mb-8 flex flex-wrap items-center gap-3 text-xs font-medium uppercase tracking-[0.2em] text-ink-500">
          <span className="inline-flex items-center gap-2 rounded-full border border-ink/15 px-3 py-1">
            <span className="h-1.5 w-1.5 rounded-full bg-ink" />
            Multi-Modal Medical Imaging AI
          </span>
          <span className="font-mono text-ink-300">v2.0</span>
        </div>
      </Reveal>

      <Reveal delay={80}>
        <h1 className="font-display max-w-4xl text-6xl font-bold leading-[0.92] tracking-tighter sm:text-7xl md:text-8xl">
          Scans in.
          <br />
          <span className="text-outline">Diagnosis</span> out.
        </h1>
      </Reveal>

      <Reveal delay={160}>
        <p className="mt-8 max-w-xl text-lg leading-relaxed text-ink-500">
          Diagnexa turns a finished medical scan into a decided, explainable, quantified result —
          across seven clinical domains — without sending you into a research lab.
        </p>
      </Reveal>

      <Reveal delay={240}>
        <div className="mt-10 flex flex-wrap items-center gap-4">
          <Link
            to="/analyze"
            className="inline-flex items-center gap-2 rounded-full bg-ink px-7 py-3.5 text-sm font-semibold text-paper transition-transform hover:-translate-y-0.5"
          >
            Launch the console
            <svg viewBox="0 0 12 12" className="h-3.5 w-3.5" fill="none" aria-hidden="true">
              <path d="M3 9L9 3M9 3H4.5M9 3V7.5" stroke="currentColor" strokeWidth="1.4" />
            </svg>
          </Link>
          <a
            href="#pipeline"
            className="inline-flex items-center gap-2 rounded-full border border-ink/20 px-7 py-3.5 text-sm font-semibold text-ink transition-colors hover:bg-ink hover:text-paper"
          >
            How it works
          </a>
        </div>
      </Reveal>

      {/* Hero telemetry strip */}
      <Reveal delay={320}>
        <div className="mt-20 grid grid-cols-2 gap-px overflow-hidden rounded-2xl border border-ink/10 bg-ink/10 sm:grid-cols-4">
          {[
            { k: "7", v: "Clinical domains" },
            { k: "10×", v: "MC-Dropout samples" },
            { k: "42ms", v: "Median inference" },
            { k: "100%", v: "Explainable output" },
          ].map((s) => (
            <div key={s.v} className="bg-paper p-5">
              <div className="font-mono text-3xl font-bold">{s.k}</div>
              <div className="mt-1 text-xs uppercase tracking-wider text-ink-500">{s.v}</div>
            </div>
          ))}
        </div>
      </Reveal>
    </div>
  </section>
);
