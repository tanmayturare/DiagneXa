import { type FC } from "react";
import { Reveal } from "./Reveal";

const STEPS = [
  {
    n: "01",
    title: "Ingest",
    body: "Drop a scan — PNG, JPG or DICOM. In-memory de-identification scrubs PHI before the model ever sees it.",
  },
  {
    n: "02",
    title: "Verify",
    body: "A zero-shot BiomedCLIP gate checks the image actually matches the chosen domain before inference.",
  },
  {
    n: "03",
    title: "Infer",
    body: "The domain specialist classifies. Monte-Carlo Dropout quantifies how certain the model actually is.",
  },
  {
    n: "04",
    title: "Gate",
    body: "Out-of-distribution scoring flags scans the model shouldn't be answering — and says so explicitly.",
  },
  {
    n: "05",
    title: "Explain",
    body: "Grad-CAM returns the pixels that drove the call, plus a full structured report you can export.",
  },
];

export const LandingPipeline: FC = () => (
  <section id="pipeline" className="grid-paper border-b border-ink/10 py-20 md:py-28">
    <div className="mx-auto max-w-7xl px-6 text-paper">
      <Reveal>
        <div className="mb-12 flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="font-mono text-xs uppercase tracking-[0.25em] text-paper/50">02 · How it works</p>
            <h2 className="font-display mt-3 max-w-2xl text-4xl font-bold tracking-tighter sm:text-5xl">
              From scan to decision in <span className="text-outline-light">five moves</span>.
            </h2>
          </div>
          <p className="max-w-sm text-sm leading-relaxed text-paper/60">
            No manual model surgery. No blank timeline. One request in, one explainable report out.
          </p>
        </div>
      </Reveal>

      <div className="grid gap-px overflow-hidden rounded-2xl border border-paper/15 bg-paper/15 sm:grid-cols-2 lg:grid-cols-5">
        {STEPS.map((s, i) => (
          <Reveal key={s.n} delay={i * 70} className="bg-[#0a0a0a]">
            <div className="flex h-full flex-col gap-4 p-6">
              <span className="font-mono text-3xl font-bold text-paper/30">{s.n}</span>
              <h3 className="font-display text-lg font-bold tracking-tight">{s.title}</h3>
              <p className="text-sm leading-relaxed text-paper/60">{s.body}</p>
            </div>
          </Reveal>
        ))}
      </div>
    </div>
  </section>
);
