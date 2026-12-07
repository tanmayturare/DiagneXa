import { type FC } from "react";
import { Link } from "react-router-dom";
import { Reveal } from "./Reveal";

const TIERS = [
  {
    name: "Research",
    price: "$0",
    period: "/month",
    desc: "Full console access for academic exploration",
    bullets: [
      "7 clinical domains",
      "MC-Dropout + OOD + Grad-CAM",
      "Export clinical JSON",
      "Community support",
    ],
    cta: "Open console",
    to: "/analyze" as string,
    anchor: null as string | null,
  },
  {
    name: "Institution",
    price: "Custom",
    period: "",
    desc: "Deployed, supported, audit-ready",
    bullets: [
      "Everything in Research",
      "On-prem / private cloud",
      "SLA + HIPAA-ready infra",
      "Dedicated support channel",
      "Model customization",
    ],
    cta: "Contact sales",
    to: "" as string,
    anchor: "#contact" as string | null,
  },
];

export const LandingAccess: FC = () => (
  <section id="access" className="border-b border-ink/10 py-20 md:py-28">
    <div className="mx-auto max-w-7xl px-6">
      <Reveal>
        <div className="mb-12 flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="font-mono text-xs uppercase tracking-[0.25em] text-ink-500">05 · Access</p>
            <h2 className="font-display mt-3 max-w-2xl text-4xl font-bold tracking-tighter sm:text-5xl">
              Try the whole <span className="text-outline">editor</span> before we ask for anything.
            </h2>
          </div>
          <p className="max-w-sm text-sm leading-relaxed text-ink-500">
            Research is free. Institutions get deployment, SLAs, and customization.
          </p>
        </div>
      </Reveal>

      <Reveal delay={80}>
        <div className="grid gap-px overflow-hidden rounded-2xl border border-ink/10 bg-ink/10 md:grid-cols-2">
          {TIERS.map((t, i) => {
            const dark = i === 1;
            return (
              <div key={t.name} className={`relative flex flex-col p-6 ${dark ? "bg-ink text-paper" : "bg-paper"}`}>
                {dark && (
                  <span className="absolute -top-3 right-3 rounded-full bg-ink px-3 py-1 text-[10px] font-bold uppercase tracking-wider text-paper ring-1 ring-paper/40">
                    Recommended
                  </span>
                )}
                <h3 className={`font-display mt-2 text-2xl font-bold ${dark ? "text-paper" : "text-ink"}`}>{t.name}</h3>
                <div className="mt-4 flex items-baseline gap-1">
                  <span className={`font-display text-5xl font-bold ${dark ? "text-paper" : "text-ink"}`}>{t.price}</span>
                  <span className={`text-sm font-medium ${dark ? "text-paper/70" : "text-ink-500"}`}>{t.period}</span>
                </div>
                <p className={`mt-4 text-sm leading-relaxed ${dark ? "text-paper/60" : "text-ink-500"}`}>{t.desc}</p>
                <ul className="mt-6 flex-1 space-y-3">
                  {t.bullets.map((b) => (
                    <li
                      key={b}
                      className={`flex items-start gap-2 text-sm leading-relaxed ${dark ? "text-paper/60" : "text-ink-500"}`}
                    >
                      <svg viewBox="0 0 10 10" className="mt-1 h-2.5 w-2.5 flex-shrink-0" fill="none" aria-hidden="true">
                        <circle cx="5" cy="5" r="4.5" stroke="currentColor" strokeWidth="1.5" />
                      </svg>
                      {b}
                    </li>
                  ))}
                </ul>

                {t.anchor ? (
                  <a
                    href={t.anchor}
                    className={`mt-8 inline-flex items-center justify-center rounded-full px-6 py-3 text-sm font-semibold transition-transform hover:-translate-y-0.5 ${
                      dark ? "border border-paper/30 text-paper hover:bg-paper hover:text-ink" : "bg-ink text-paper hover:bg-ink-900"
                    }`}
                  >
                    {t.cta}
                  </a>
                ) : (
                  <Link
                    to={t.to}
                    className={`mt-8 inline-flex items-center justify-center rounded-full px-6 py-3 text-sm font-semibold transition-transform hover:-translate-y-0.5 ${
                      dark ? "border border-paper/30 text-paper hover:bg-paper hover:text-ink" : "bg-ink text-paper hover:bg-ink-900"
                    }`}
                  >
                    {t.cta}
                    <svg viewBox="0 0 12 12" className="ml-2 h-3.5 w-3.5" fill="none" aria-hidden="true">
                      <path d="M3 9L9 3M9 3H4.5M9 3V7.5" stroke="currentColor" strokeWidth="1.4" />
                    </svg>
                  </Link>
                )}
              </div>
            );
          })}
        </div>
      </Reveal>
    </div>
  </section>
);
