import { type FC, type ComponentType, useMemo, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertTriangle,
  CheckCircle2,
  BrainCircuit,
  ShieldCheck,
  Fingerprint,
  Gauge,
  Download,
  Layers,
  ImageOff,
  Cpu,
} from "lucide-react";
import { PredictionResponse, TopPrediction, toImageSrc } from "../types";

interface AnalysisBentoGridProps {
  report: PredictionResponse | null;
  loading?: boolean;
  error?: string | null;
  /** Data-URL of the uploaded original image (for side-by-side compare) */
  originalImage?: string | null;
}

/** Staggered spring entrance for Bento cards */
const cardSpring = {
  type: "spring",
  stiffness: 260,
  damping: 26,
} as const;

const cardEnter = { opacity: 0, y: 16 };

/* ============================ Primary Diagnosis ============================ */

const ConfidenceRing: FC<{ value: number | undefined; size?: number }> = ({ value, size = 148 }) => {
  const clamped = value !== undefined ? Math.max(0, Math.min(1, value)) : 0;
  const radius = (size - 14) / 2;
  const circumference = 2 * Math.PI * radius;
  const pct = Math.round(clamped * 100);

  return (
    <div className="relative flex items-center justify-center" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="-rotate-90" aria-hidden="true">
        <circle cx={size / 2} cy={size / 2} r={radius} fill="none" stroke="rgba(10,10,10,0.1)" strokeWidth="8" />
        <motion.circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="url(#confidenceGradient)"
          strokeWidth="8"
          strokeLinecap="round"
          strokeDasharray={circumference}
          initial={{ strokeDashoffset: circumference }}
          animate={{ strokeDashoffset: circumference * (1 - clamped) }}
          transition={{ duration: 1.2, ease: [0.22, 1, 0.36, 1], delay: 0.2 }}
        />
        <defs>
          <linearGradient id="confidenceGradient" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#0a0a0a" />
            <stop offset="100%" stopColor="#6b6b6b" />
          </linearGradient>
        </defs>
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <motion.span
          initial={{ opacity: 0, scale: 0.9 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ delay: 0.4, duration: 0.5 }}
          className="font-mono text-3xl font-bold text-ink"
        >
          {value !== undefined ? `${pct}%` : "—"}
        </motion.span>
        <span className="mt-1 text-[10px] font-semibold uppercase tracking-widest text-ink-500">Confidence</span>
      </div>
    </div>
  );
};

const ProbabilityBars: FC<{ predictions: TopPrediction[]; taskType: string }> = ({ predictions, taskType }) => (
  <div className="space-y-3" role="list" aria-label="Prediction rankings">
    {predictions.length === 0 && (
      <p className="py-6 text-center text-sm text-ink-500">No ranked predictions returned</p>
    )}
    {predictions.map((p, idx) => {
      const label = p.class ?? p.grade ?? "Unknown";
      const pct = Math.round(p.probability * 100);
      const isTop = idx === 0;
      return (
        <div key={`${label}-${idx}`} role="listitem" className="group">
          <div className="mb-1.5 flex items-center justify-between text-sm">
            <div className="flex items-center gap-2">
              {isTop && (
                <span
                  className="rounded-full bg-ink px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-paper"
                >
                  {taskType === "ordinal" ? "Grade" : taskType === "multilabel" ? "Top Hit" : "Predicted"}
                </span>
              )}
              <span className={`font-medium ${isTop ? "text-ink" : "text-ink-700"}`}>{label}</span>
            </div>
            <span className={`font-mono text-xs ${isTop ? "text-ink" : "text-ink-500"}`}>{pct}%</span>
          </div>
          <div
            className="h-2.5 overflow-hidden rounded-full"
            style={{ background: "rgba(10,10,10,0.06)", border: "1px solid rgba(10,10,10,0.08)" }}
          >
            <motion.div
              className="h-full rounded-full"
              style={{
                background: isTop ? "#0a0a0a" : "#8a8a8a",
              }}
              initial={{ width: 0 }}
              animate={{ width: `${pct}%` }}
              transition={{ ...cardSpring, delay: 0.15 + idx * 0.08 }}
              role="img"
              aria-label={`${label}: ${pct}%`}
            />
          </div>
        </div>
      );
    })}
  </div>
);

/* ======================== Cognitive Safety & Gatekeeper ===================== */

const UncertaintyMeter: FC<{ label: string; value: number[] | null; accent: string }> = ({ label, value, accent }) => {
  const top = value && value.length > 0 ? value[0] : null;
  // Normalise: uncertainties here typically live in [0, ~2]; cap at 1 for the bar
  const pct = top !== null ? Math.max(0, Math.min(1, top)) * 100 : 0;

  return (
    <div>
      <div className="mb-1.5 flex items-center justify-between text-xs">
        <span className="font-medium text-ink-500">{label}</span>
        {top !== null ? (
          <span className="font-mono text-ink-700">{top.toFixed(3)}</span>
        ) : (
          <span className="text-ink-300">n/a</span>
        )}
      </div>
      <div
        className="h-2 overflow-hidden rounded-full"
        style={{ background: "rgba(10,10,10,0.06)", border: "1px solid rgba(10,10,10,0.08)" }}
      >
        <motion.div
          className="h-full rounded-full"
          style={{ background: accent }}
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ ...cardSpring, delay: 0.3 }}
        />
      </div>
    </div>
  );
};

const OodPill: FC<{ isOod: boolean; score: number; threshold: number }> = ({ isOod, score, threshold }) => (
  <div
    className="flex items-center justify-between gap-3 rounded-2xl px-4 py-3.5"
    style={
      isOod
        ? { background: "rgba(10,10,10,0.05)", border: "1.5px dashed #0a0a0a" }
        : { background: "#0a0a0a", border: "1.5px solid #0a0a0a" }
    }
    role="status"
  >
    <div className="flex items-center gap-3">
      {isOod ? (
        <span className="flex h-10 w-10 items-center justify-center rounded-full bg-ink/10">
          <AlertTriangle className="h-5 w-5 text-ink" aria-hidden="true" />
        </span>
      ) : (
        <span className="flex h-10 w-10 items-center justify-center rounded-full bg-paper/15">
          <CheckCircle2 className="h-5 w-5 text-paper" aria-hidden="true" />
        </span>
      )}
      <div>
        <p className={`text-sm font-bold ${isOod ? "text-ink" : "text-paper"}`}>
          {isOod ? "OOD Flagged" : "In-Distribution"}
        </p>
        <p className={`font-mono text-[11px] ${isOod ? "text-ink-500" : "text-paper/60"}`}>
          score {score.toFixed(3)} · threshold {threshold.toFixed(3)}
        </p>
      </div>
    </div>
    <Gauge className={`h-5 w-5 ${isOod ? "text-ink/50" : "text-paper/60"}`} aria-hidden="true" />
  </div>
);

/* ========================== Visual Explainability =========================== */

const GradcamCard: FC<{
  report: PredictionResponse;
  originalImage: string | null;
}> = ({ report, originalImage }) => {
  const [mode, setMode] = useState<"compare" | "heatmap">("compare");
  const [opacity, setOpacity] = useState(0.85);

  const overlaySrc = toImageSrc(report.gradcam_base64);

  const exportJson = () => {
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `diagnexa_${report.modality}_${report.file_hash_sha256.slice(0, 12)}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <h3 className="flex items-center gap-2.5 text-sm font-bold text-ink">
          <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-ink text-paper">
            <Layers className="h-4 w-4" aria-hidden="true" />
          </span>
          Visual Explainability · Grad-CAM
        </h3>

        {/* Mode toggle */}
        <div
          className="flex rounded-full p-1"
          style={{ background: "rgba(10,10,10,0.04)", border: "1px solid rgba(10,10,10,0.1)" }}
          role="tablist"
          aria-label="Grad-CAM display mode"
        >
          {(["compare", "heatmap"] as const).map((m) => (
            <button
              key={m}
              type="button"
              role="tab"
              aria-selected={mode === m}
              onClick={() => setMode(m)}
              className={`relative rounded-full px-3 py-1.5 text-[11px] font-semibold transition-colors ${
                mode === m ? "text-paper" : "text-ink-500 hover:text-ink"
              }`}
            >
              {mode === m && (
                <motion.span
                  layoutId="gradcam-mode-pill"
                  transition={{ type: "spring", stiffness: 420, damping: 34 }}
                  className="absolute inset-0 rounded-full bg-ink"
                  aria-hidden="true"
                />
              )}
              <span className="relative z-10">{m === "compare" ? "Compare" : "Heatmap"}</span>
            </button>
          ))}
        </div>
      </div>

      {!overlaySrc ? (
        <div
          className="flex h-56 flex-col items-center justify-center gap-3 rounded-xl text-center"
          style={{ background: "rgba(10,10,10,0.03)", border: "1px dashed rgba(10,10,10,0.15)" }}
        >
          <ImageOff className="h-7 w-7 text-ink-300" aria-hidden="true" />
          <p className="text-sm text-ink-500">No heatmap generated for this run</p>
        </div>
      ) : (
        <>
          {/* Side-by-side or solo heatmap */}
          <div className={`grid gap-3 ${mode === "compare" && originalImage ? "sm:grid-cols-2" : ""}`}>
            {mode === "compare" && originalImage && (
              <figure className="relative overflow-hidden rounded-xl" style={{ border: "1px solid rgba(10,10,10,0.1)" }}>
                <img src={originalImage} alt="Original scan" className="aspect-square w-full object-cover" />
                <figcaption className="absolute left-2 top-2 rounded-full bg-ink/80 px-2.5 py-1 text-[10px] font-bold uppercase tracking-wider text-paper">
                  Original
                </figcaption>
              </figure>
            )}
            <figure className="relative overflow-hidden rounded-xl" style={{ background: "#111111", border: "1px solid rgba(10,10,10,0.2)" }}>
              <div className="relative w-full">
                {mode === "compare" && originalImage ? (
                  <>
                    <img src={originalImage} alt="Original under heatmap" className="aspect-square w-full object-cover" />
                    <motion.img
                      src={overlaySrc}
                      alt="Grad-CAM heatmap overlay"
                      className="absolute inset-0 h-full w-full object-cover"
                      initial={{ opacity: 0 }}
                      animate={{ opacity }}
                      transition={{ duration: 0.25 }}
                    />
                  </>
                ) : (
                  <img src={overlaySrc} alt="Grad-CAM heatmap overlay" className="aspect-square w-full object-cover" />
                )}
              </div>
              <figcaption className="absolute right-2 top-2 rounded-full bg-ink/80 px-2.5 py-1 text-[10px] font-bold uppercase tracking-wider text-paper">
                Grad-CAM
              </figcaption>
            </figure>
          </div>

          {/* Opacity slider */}
          {mode === "compare" && originalImage && (
            <div className="mt-4">
              <label htmlFor="gradcam-opacity" className="mb-2 flex items-center justify-between text-xs">
                <span className="font-semibold uppercase tracking-wider text-ink-500">Heatmap Opacity</span>
                <span className="font-mono text-ink-700">{Math.round(opacity * 100)}%</span>
              </label>
              <input
                id="gradcam-opacity"
                type="range"
                min={0}
                max={1}
                step={0.01}
                value={opacity}
                onChange={(e) => setOpacity(Number(e.target.value))}
                className="w-full"
                aria-label="Grad-CAM heatmap opacity"
              />
            </div>
          )}
        </>
      )}

      {/* Export Clinical JSON */}
      <button type="button" onClick={exportJson} className="btn-primary mt-4 w-full">
        <Download className="h-4 w-4" aria-hidden="true" />
        Export Clinical JSON
      </button>
    </div>
  );
};

/* ============================ Main Bento Grid ============================== */

export const AnalysisBentoGrid: FC<AnalysisBentoGridProps> = ({ report, loading, error, originalImage }) => {
  // Memoised derived data
  const displayPredictions = useMemo(() => report?.top_predictions ?? [], [report?.top_predictions]);
  const taskType = useMemo(() => {
    // Heuristic: ordinal (retina) uses `grade`, multilabel uses many classes
    if (report?.top_predictions?.some((p) => p.grade !== undefined)) return "ordinal";
    return "multilabel";
  }, [report?.top_predictions]);

  const confidence =
    typeof report?.predictions.confidence === "number"
      ? report.predictions.confidence
      : report?.top_predictions?.[0]?.probability;

  const mcEnabled = report?.uncertainty !== null;

  // ---- Loading skeleton ----
  if (loading) {
    return (
      <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-3" role="status" aria-label="Loading analysis results">
        {[1, 2, 3].map((i) => (
          <div key={i} className="glass-card animate-pulse p-6">
            <div className="mb-4 h-5 w-1/3 rounded bg-ink/10" />
            <div className="h-24 w-full rounded-xl bg-ink/10" />
            <div className="mt-4 h-4 w-2/3 rounded bg-ink/10" />
          </div>
        ))}
      </div>
    );
  }

  // ---- Error state ----
  if (error) {
    return (
      <motion.div
        initial={cardEnter}
        animate={{ opacity: 1, y: 0 }}
        transition={cardSpring}
        className="glass-card p-6"
        role="alert"
      >
        <div className="flex items-start gap-4">
          <span className="flex h-11 w-11 flex-shrink-0 items-center justify-center rounded-2xl bg-ink/10">
            <AlertTriangle className="h-5 w-5 text-ink" aria-hidden="true" />
          </span>
          <div>
            <h3 className="text-base font-bold text-ink">Analysis Failed</h3>
            <p className="mt-1 text-sm text-ink-500">{error}</p>
          </div>
        </div>
      </motion.div>
    );
  }

  // ---- Empty state ----
  if (!report) {
    return (
      <motion.div
        initial={cardEnter}
        animate={{ opacity: 1, y: 0 }}
        transition={cardSpring}
        className="glass-card flex flex-col items-center justify-center gap-4 p-12 text-center"
      >
        <span className="flex h-16 w-16 items-center justify-center rounded-3xl bg-ink text-paper">
          <BrainCircuit className="h-8 w-8" aria-hidden="true" />
        </span>
        <div>
          <h3 className="text-lg font-bold text-ink">Awaiting First Scan</h3>
          <p className="mx-auto mt-1 max-w-md text-sm text-ink-500">
            Upload a medical image and select a clinical domain to run AI-powered classification,
            uncertainty quantification and explainability.
          </p>
        </div>
      </motion.div>
    );
  }

  const ood = report.ood_status;

  return (
    <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-3" role="region" aria-label="Analysis results">
      {/* 1 · Primary Diagnosis */}
      <motion.article
        initial={cardEnter}
        animate={{ opacity: 1, y: 0 }}
        transition={cardSpring}
        className="glass-card p-5 md:col-span-1"
        aria-labelledby="diagnosis-heading"
      >
        <div className="mb-4 flex items-center justify-between">
          <h3 id="diagnosis-heading" className="flex items-center gap-2.5 text-sm font-bold text-ink">
            <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-ink text-paper">
              <Cpu className="h-4 w-4" aria-hidden="true" />
            </span>
            Primary Diagnosis
          </h3>
          <span className="badge font-mono text-[10px] text-ink-500 uppercase">{report.modality}</span>
        </div>

        <div className="flex flex-col items-center gap-5 sm:flex-row sm:items-center">
          <ConfidenceRing value={confidence} />
          <div className="w-full flex-1">
            <ProbabilityBars predictions={displayPredictions} taskType={taskType} />
          </div>
        </div>
      </motion.article>

      {/* 2 · Cognitive Safety & Gatekeeper */}
      <motion.article
        initial={cardEnter}
        animate={{ opacity: 1, y: 0 }}
        transition={{ ...cardSpring, delay: 0.08 }}
        className="glass-card p-5"
        aria-labelledby="safety-heading"
      >
        <h3 id="safety-heading" className="mb-4 flex items-center gap-2.5 text-sm font-bold text-ink">
          <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-ink/90 text-paper">
            <ShieldCheck className="h-4 w-4" aria-hidden="true" />
          </span>
          Cognitive Safety · Gatekeeper
        </h3>

        {/* Zero-Shot BiomedCLIP modality match badge */}
        <div
          className="mb-4 flex items-center gap-3 rounded-2xl px-4 py-3"
          style={{ background: "rgba(10,10,10,0.04)", border: "1px solid rgba(10,10,10,0.12)" }}
        >
          <Fingerprint className="h-5 w-5 flex-shrink-0 text-ink-700" aria-hidden="true" />
          <div className="min-w-0 flex-1">
            <p className="text-xs font-bold text-ink">Zero-Shot BiomedCLIP Modality Match</p>
            <p className="truncate font-mono text-[11px] text-ink-500">verified · {report.modality} domain</p>
          </div>
          <CheckCircle2 className="h-4 w-4 flex-shrink-0 text-ink-700" aria-hidden="true" />
        </div>

        {/* OOD status pill */}
        <OodPill isOod={ood.is_ood} score={ood.score} threshold={ood.threshold} />

        {/* Uncertainty meters */}
        <div className="mt-4 space-y-3.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-ink-500">MC-Dropout Uncertainty</span>
            {!mcEnabled && (
              <span
                className="rounded-full px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-ink-500"
                style={{ background: "rgba(10,10,10,0.05)", border: "1px solid rgba(10,10,10,0.1)" }}
              >
                Disabled
              </span>
            )}
          </div>
          <UncertaintyMeter label="Epistemic" value={report.uncertainty?.epistemic ?? null} accent="#0a0a0a" />
          <UncertaintyMeter label="Aleatoric" value={report.uncertainty?.aleatoric ?? null} accent="#404040" />
          <UncertaintyMeter label="Predictive Entropy" value={report.uncertainty?.predictive_entropy ?? null} accent="#8a8a8a" />
        </div>
      </motion.article>

      {/* 3 · Visual Explainability (Grad-CAM) */}
      <motion.article
        initial={cardEnter}
        animate={{ opacity: 1, y: 0 }}
        transition={{ ...cardSpring, delay: 0.16 }}
        className="glass-card xl:col-span-1 md:col-span-2 xl:col-span-1"
      >
        <GradcamCard report={report} originalImage={originalImage ?? null} />
      </motion.article>

      {/* 4 · Metadata footer strip */}
      <motion.article
        initial={cardEnter}
        animate={{ opacity: 1, y: 0 }}
        transition={{ ...cardSpring, delay: 0.22 }}
        className="glass-card p-5 md:col-span-2 xl:col-span-3"
        aria-label="Analysis metadata"
      >
        <dl className="grid grid-cols-2 gap-4 sm:grid-cols-4">
          <div>
            <dt className="text-[10px] font-semibold uppercase tracking-widest text-ink-500">OOD Method</dt>
            <dd className="mt-1 font-mono text-sm text-ink capitalize">{ood.method}</dd>
          </div>
          <div>
            <dt className="text-[10px] font-semibold uppercase tracking-widest text-ink-500">File Hash</dt>
            <dd className="mt-1 truncate font-mono text-sm text-ink">{report.file_hash_sha256.slice(0, 20)}…</dd>
          </div>
          <div>
            <dt className="text-[10px] font-semibold uppercase tracking-widest text-ink-500">Timestamp</dt>
            <dd className="mt-1 font-mono text-sm text-ink">{report.timestamp}</dd>
          </div>
          <div>
            <dt className="text-[10px] font-semibold uppercase tracking-widest text-ink-500">Status</dt>
            <dd className="mt-1 flex items-center gap-2">
              <span
                className="h-2 w-2 rounded-full bg-ink"
                aria-hidden="true"
              />
              <span className="font-mono text-sm text-ink">{report.status}</span>
            </dd>
          </div>
        </dl>
        <p className="mt-4 border-t pt-3 text-center text-[11px] text-ink-500" style={{ borderColor: "rgba(10,10,10,0.1)" }}>
          Research tool — results are for academic purposes only and must not drive clinical decisions without independent validation.
        </p>
      </motion.article>
    </div>
  );
};
