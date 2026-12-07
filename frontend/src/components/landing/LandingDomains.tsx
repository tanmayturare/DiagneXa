import { type FC } from "react";
import { Reveal } from "./Reveal";

const DOMAINS = [
  { name: "Chest X-Ray", arch: "DenseNet-121", task: "Multi-Label", classes: 8 },
  { name: "Skin Lesion", arch: "EfficientNet-B0", task: "Multi-Class", classes: 7 },
  { name: "Retinal Fundus", arch: "EfficientNet-B0", task: "Ordinal", classes: 5 },
  { name: "Brain MRI", arch: "EfficientNet-B2", task: "Multi-Class", classes: 3 },
  { name: "Bone X-Ray", arch: "DenseNet-169", task: "Multi-Class", classes: 2 },
  { name: "Breast Ultrasound", arch: "EfficientNet-B2", task: "Multi-Class", classes: 3 },
  { name: "Histopathology", arch: "DenseNet-121", task: "Multi-Class", classes: 2 },
];

const MARQUEE = ["CHST X-RAY", "SKIN", "RETINA", "BRAIN", "BONE", "ULTRASOUND", "PATHOLOGY"];

export const LandingDomains: FC = () => (
  <section id="domains" className="border-b border-ink/10 py-20 md:py-28">
    <div className="mx-auto max-w-7xl px-6">
      <Reveal>
        <div className="mb-10 flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="font-mono text-xs uppercase tracking-[0.25em] text-ink-500">01 · Capabilities</p>
            <h2 className="font-display mt-3 max-w-2xl text-4xl font-bold tracking-tighter sm:text-5xl">
              One scanner. <span className="text-outline">Seven</span> specialists.
            </h2>
          </div>
          <p className="max-w-sm text-sm leading-relaxed text-ink-500">
            Each domain routes through a purpose-built specialist network with its own class taxonomy,
            uncertainty profile and OOD gate — then reports in one structured format.
          </p>
        </div>
      </Reveal>

      {/* Marquee strip */}
      <Reveal delay={80}>
        <div className="relative overflow-hidden border-y border-ink/10 py-4" aria-hidden="true">
          <div className="animate-marquee flex w-max">
            {[0, 1].map((rep) => (
              <div key={rep} className="flex shrink-0">
                {MARQUEE.map((m) => (
                  <span key={`${rep}-${m}`} className="font-display mx-6 text-2xl font-bold tracking-tighter text-ink-300">
                    {m}
                  </span>
                ))}
              </div>
            ))}
          </div>
        </div>
      </Reveal>

      {/* Domain cards */}
      <div className="mt-10 grid gap-px overflow-hidden rounded-2xl border border-ink/10 bg-ink/10 sm:grid-cols-2 lg:grid-cols-4">
        {DOMAINS.map((d, i) => (
          <Reveal key={d.name} delay={i * 60} className="bg-paper">
            <article className="group flex h-full flex-col justify-between p-5 transition-colors hover:bg-ink hover:text-paper">
              <div>
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs text-ink-300 transition-colors group-hover:text-ink-300">
                    /{String(i + 1).padStart(2, "0")}
                  </span>
                  <span className="rounded-full border border-ink/15 px-2.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-ink-500 transition-colors group-hover:border-ink-200 group-hover:text-ink-300">
                    {d.task}
                  </span>
                </div>
                <h3 className="font-display mt-6 text-xl font-bold tracking-tight">{d.name}</h3>
              </div>
              <div className="mt-8 flex items-center justify-between border-t border-ink/10 pt-3 font-mono text-xs text-ink-500 transition-colors group-hover:border-ink-200 group-hover:text-ink-300">
                <span>{d.arch}</span>
                <span>{d.classes} classes</span>
              </div>
            </article>
          </Reveal>
        ))}

        {/* Fill card: pipeline */}
        <Reveal delay={DOMAINS.length * 60} className="bg-paper">
          <div className="flex h-full flex-col justify-between p-5">
            <span className="font-mono text-xs uppercase tracking-wider text-ink-300">+ Any modality</span>
            <p className="font-display mt-6 text-lg font-bold tracking-tight">
              Zero-shot verification before every run.
            </p>
          </div>
        </Reveal>
      </div>
    </div>
  </section>
);
