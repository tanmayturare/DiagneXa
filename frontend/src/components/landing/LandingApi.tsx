import { type FC } from "react";
import { Reveal } from "./Reveal";

const ENDPOINTS = [
  { method: "GET", path: "/health", desc: "System status + active domains" },
  { method: "GET", path: "/api/v1/modalities", desc: "All 7 domain metadata + class lists" },
  { method: "POST", path: "/api/v1/predict/:modality", desc: "Run inference on an uploaded scan" },
  { method: "POST", path: "/api/v1/validate", desc: "Quick file format validation" },
];

export const LandingApi: FC = () => (
  <section id="api" className="border-b border-ink/10 py-20 md:py-28">
    <div className="mx-auto max-w-7xl px-6">
      <Reveal>
        <div className="mb-12 flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="font-mono text-xs uppercase tracking-[0.25em] text-ink-500">03 · API</p>
            <h2 className="font-display mt-3 max-w-2xl text-4xl font-bold tracking-tighter sm:text-5xl">
              One contract. <span className="text-outline">Four</span> calls.
            </h2>
          </div>
          <p className="max-w-sm text-sm leading-relaxed text-ink-500">
            RESTful, CORS-enabled, zero-auth for research. Swagger at <code className="font-mono">/docs</code>.
          </p>
        </div>
      </Reveal>

      <Reveal delay={80}>
        <div className="grid gap-px overflow-hidden rounded-2xl border border-ink/10 bg-ink/10 sm:grid-cols-2 lg:grid-cols-4">
          {ENDPOINTS.map((e) => (
            <div key={e.path} className="bg-paper p-5">
              <div className="mb-3 flex items-center gap-2">
                <span
                  className={`rounded px-2 py-0.5 font-mono text-[10px] font-bold uppercase ${
                    e.method === "POST" ? "bg-ink text-paper" : "border border-ink/20 text-ink"
                  }`}
                >
                  {e.method}
                </span>
              </div>
              <code className="font-mono text-sm text-ink-700">{e.path}</code>
              <p className="mt-2 text-sm text-ink-500">{e.desc}</p>
            </div>
          ))}
        </div>
      </Reveal>

      <Reveal delay={160}>
        <div className="mt-10 rounded-2xl border border-ink/10 bg-ink/10 p-6 md:p-8">
          <pre className="overflow-x-auto font-mono text-xs leading-relaxed text-ink-300">{`# cURL example
curl -X POST "http://localhost:7860/api/v1/predict/chest" \\
  -H "accept: application/json" \\
  -F "file=@scan.png" \\
  -F "mc_samples=10" \\
  -F "enable_gradcam=true"

# Response
{
  "status": "success",
  "modality": "chest",
  "predictions": { "Atelectasis": 0.91, ... },
  "top_predictions": [{ "class": "Atelectasis", "probability": 0.91 }],
  "uncertainty": { "epistemic": [0.04], "aleatoric": [0.02] },
  "ood_status": { "is_ood": false, "score": 0.12, "threshold": 0.3 },
  "gradcam_base64": "data:image/png;base64,..."
}`}</pre>
        </div>
      </Reveal>
    </div>
  </section>
);
