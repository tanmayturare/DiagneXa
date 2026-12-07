import { type FC } from "react";
import { Reveal } from "./Reveal";

const BADGES = [
  { title: "Zero-Shot Gate", detail: "BiomedCLIP verifies domain match before every run" },
  { title: "OOD Detection", detail: "Isolation Forest + Mahalanobis flags out-of-distribution scans" },
  { title: "MC-Dropout", detail: "10× stochastic passes → epistemic + aleatoric uncertainty" },
  { title: "Grad-CAM", detail: "Pixel-level attention maps with clinical export" },
  { title: "DICOM Scrubber", detail: "In-memory PHI de-identification, no disk persistence" },
  { title: "Audit Trail", detail: "SHA-256 file hash + timestamp in every response" },
];

export const LandingSafety: FC = () => (
  <section id="safety" className="grid-paper border-b border-ink/10 py-20 md:py-28">
    <div className="mx-auto max-w-7xl px-6 text-paper">
      <Reveal>
        <div className="mb-12 flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="font-mono text-xs uppercase tracking-[0.25em] text-paper/50">04 · Safety</p>
            <h2 className="font-display mt-3 max-w-2xl text-4xl font-bold tracking-tighter sm:text-5xl">
              Built-in <span className="text-outline-light">guardrails</span>.
            </h2>
          </div>
          <p className="max-w-sm text-sm leading-relaxed text-paper/60">
            Every inference is gated. If the model shouldn't answer, it says so.
          </p>
        </div>
      </Reveal>

      <Reveal delay={80}>
        <div className="grid gap-px overflow-hidden rounded-2xl border border-paper/15 bg-paper/15 sm:grid-cols-2 lg:grid-cols-3">
          {BADGES.map((b) => (
            <div key={b.title} className="bg-[#0a0a0a] p-5">
              <h3 className="font-display text-base font-bold tracking-tight">{b.title}</h3>
              <p className="mt-2 text-sm leading-relaxed text-paper/60">{b.detail}</p>
            </div>
          ))}
        </div>
      </Reveal>

      <Reveal delay={160}>
        <div className="mt-10 rounded-2xl border border-paper/15 bg-[#0a0a0a] p-6 md:p-8">
          <p className="mb-3 font-mono text-xs uppercase tracking-wider text-paper/50">Research disclaimer</p>
          <p className="text-sm leading-relaxed text-paper/70">
            Diagnexa 2.0 is a research prototype. Outputs are for academic exploration only and must not be
            used for clinical decision-making without independent validation by qualified medical professionals.
          </p>
        </div>
      </Reveal>
    </div>
  </section>
);
