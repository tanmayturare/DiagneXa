import { type FC, type ComponentType, useState, useEffect } from "react";
import { motion } from "framer-motion";
import { Loader2, Brain, Zap, Shield, FileText, Bone, Eye, HeartPulse, Microscope, Radar, Sparkles, AlertTriangle } from "lucide-react";
import { ModalitiesResponse, ModalityInfo } from "../types";
import { api, getErrorMessage } from "../api";

const DOMAIN_ICONS: Record<string, ComponentType<{ className?: string }>> = {
  chest: HeartPulse,
  skin: Sparkles,
  retina: Eye,
  brain: Brain,
  bone: Bone,
  ultrasound: Radar,
  pathology: Microscope,
};

/* Grayscale ink-tones for icon tiles */
const DOMAIN_TILES: Record<string, string> = {
  chest: "#0a0a0a",
  skin: "#161616",
  retina: "#2a2a2a",
  brain: "#333333",
  bone: "#1a1a1a",
  ultrasound: "#404040",
  pathology: "#4d4d4d",
};

const TASK_BADGE: Record<string, { text: string; bg: string; border: string; color: string }> = {
  multilabel: { text: "Multi-Label", bg: "rgba(10,10,10,0.06)", border: "rgba(10,10,10,0.2)", color: "#0a0a0a" },
  multiclass: { text: "Multi-Class", bg: "rgba(10,10,10,0.04)", border: "rgba(10,10,10,0.15)", color: "#333333" },
  ordinal: { text: "Ordinal", bg: "rgba(10,10,10,0.08)", border: "rgba(10,10,10,0.25)", color: "#161616" },
};

export const ModalitiesPage: FC = () => {
  const [modalities, setModalities] = useState<ModalityInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        const res = await api.get<ModalitiesResponse>("/api/v1/modalities");
        if (!cancelled) setModalities(res.data?.modalities ?? []);
      } catch (e) {
        if (!cancelled) setError(getErrorMessage(e));
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    load();
    return () => {
      cancelled = true;
    };
  }, []);

  if (loading) {
    return (
      <div className="space-y-8" role="status" aria-label="Loading modalities">
        <header>
          <h1 className="font-display text-3xl font-extrabold tracking-tight">
            <span className="text-gradient">Clinical Domains</span>
          </h1>
          <p className="mt-2 text-sm text-ink-500">Specialized AI models across radiology, dermatology, ophthalmology and pathology</p>
        </header>
        <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-3">
          {[1, 2, 3].map((i) => (
            <div key={i} className="glass-card animate-pulse p-6">
              <div className="mb-4 h-9 w-9 rounded-xl bg-ink/10" />
              <div className="h-5 w-1/2 rounded bg-ink/10" />
              <div className="mt-3 h-4 w-full rounded bg-ink/10" />
              <div className="mt-2 h-4 w-2/3 rounded bg-ink/10" />
            </div>
          ))}
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="space-y-6">
        <header>
          <h1 className="font-display text-3xl font-extrabold tracking-tight">
            <span className="text-gradient">Clinical Domains</span>
          </h1>
        </header>
        <div className="glass-card flex items-start gap-4 border-ink/15 p-6" role="alert">
          <AlertTriangle className="h-6 w-6 flex-shrink-0 text-ink" aria-hidden="true" />
          <div>
            <h3 className="text-base font-bold text-ink">Failed to Load Domains</h3>
            <p className="mt-1 text-sm text-ink-500">{error}</p>
            <button type="button" onClick={() => window.location.reload()} className="btn-primary mt-3">
              Retry
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-8">
      <motion.header initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}>
        <h1 className="font-display text-3xl font-extrabold tracking-tight sm:text-4xl">
          <span className="text-gradient">Clinical Domains</span>
        </h1>
        <p className="mt-2 max-w-2xl text-sm leading-relaxed text-ink-500">
          Diagnexa 2.0 routes each scan through a domain-specialized specialist model with uncertainty
          quantification, OOD gatekeeping and pixel-level explainability.
        </p>
      </motion.header>

      <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-3">
        {modalities.map((mod, i) => {
          const Icon = DOMAIN_ICONS[mod.name] ?? Brain;
          const badge = TASK_BADGE[mod.task_type] ?? TASK_BADGE.multiclass;
          return (
            <motion.article
              key={mod.name}
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ type: "spring", stiffness: 240, damping: 24, delay: i * 0.05 }}
              className="glass-card p-5 transition-shadow hover:shadow-[0_0_40px_-16px_rgba(0,0,0,0.35)]"
            >
              <div className="mb-4 flex items-start justify-between gap-3">
                <div className="flex items-center gap-3">
                  <span
                    className="flex h-11 w-11 items-center justify-center rounded-2xl text-paper"
                    style={{ background: DOMAIN_TILES[mod.name] ?? DOMAIN_TILES.chest }}
                  >
                    <Icon className="h-5 w-5" aria-hidden="true" />
                  </span>
                  <div>
                    <h3 className="text-base font-bold text-ink">{mod.display_name}</h3>
                    <p className="font-mono text-[11px] text-ink-500 capitalize">{mod.name}</p>
                  </div>
                </div>
                <span
                  className="rounded-full px-2.5 py-1 text-[10px] font-bold uppercase tracking-wider"
                  style={{ background: badge.bg, border: `1px solid ${badge.border}`, color: badge.color }}
                >
                  {badge.text}
                </span>
              </div>

              <p className="mb-4 text-xs leading-relaxed text-ink-500">{mod.description}</p>

              <div className="mb-4 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-ink-500">Architecture</span>
                  <span className="font-mono text-ink-700">{mod.architecture}</span>
                </div>
                <div className="flex items-center justify-between text-xs">
                  <span className="text-ink-500">Classes</span>
                  <span className="font-mono text-ink-700">{mod.classes.length}</span>
                </div>
              </div>

              <details className="group">
                <summary className="flex cursor-pointer items-center justify-between text-xs font-semibold text-ink">
                  <span>Class taxonomy</span>
                  <FileText className="h-3.5 w-3.5 transition-transform group-open:rotate-90" aria-hidden="true" />
                </summary>
                <ul className="mt-3 max-h-40 space-y-1.5 overflow-auto scrollbar-thin pr-1">
                  {mod.classes.map((cls, idx) => (
                    <li key={cls} className="flex items-center gap-2 text-xs text-ink-700">
                      <span
                        className="flex h-4.5 w-4.5 flex-shrink-0 items-center justify-center rounded-full font-mono text-[10px] text-ink-500"
                        style={{ background: "rgba(10,10,10,0.05)" }}
                      >
                        {idx}
                      </span>
                      <span className="truncate">{cls}</span>
                    </li>
                  ))}
                </ul>
              </details>
            </motion.article>
          );
        })}
      </div>

      {/* Summary stats */}
      <motion.section
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.4, delay: 0.1 }}
        className="glass-card p-5"
      >
        <h2 className="mb-4 text-sm font-bold text-ink">Platform Overview</h2>
        <div className="grid gap-4 sm:grid-cols-4">
          <Stat label="Domains" value={modalities.length} icon={Brain} accent="#0a0a0a" />
          <Stat
            label="Total Classes"
            value={modalities.reduce((sum, m) => sum + m.classes.length, 0)}
            icon={FileText}
            accent="#333333"
          />
          <Stat
            label="Architectures"
            value={[...new Set(modalities.map((m) => m.architecture))].length}
            icon={Zap}
            accent="#6b6b6b"
          />
          <Stat
            label="Task Types"
            value={[...new Set(modalities.map((m) => m.task_type))].length}
            icon={Shield}
            accent="#b5b5b5"
          />
        </div>
      </motion.section>
    </div>
  );
};

const Stat: FC<{ label: string; value: number; icon: ComponentType<{ className?: string }>; accent: string }> = ({
  label,
  value,
  icon: Icon,
  accent,
}) => (
  <div className="flex items-center gap-3 rounded-2xl p-4" style={{ background: "rgba(10,10,10,0.03)", border: "1px solid rgba(10,10,10,0.08)" }}>
    <div className="flex h-11 w-11 flex-shrink-0 items-center justify-center rounded-xl text-paper" style={{ background: accent }}>
      <Icon className="h-5 w-5" aria-hidden="true" />
    </div>
    <div>
      <p className="text-2xl font-bold text-ink tabular-nums">{value}</p>
      <p className="text-xs text-ink-500">{label}</p>
    </div>
  </div>
);
