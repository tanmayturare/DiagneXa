import { type FC, useState, useEffect, useRef } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  ChevronDown,
  Check,
  Loader2,
  X,
  Bone,
  Brain,
  Eye,
  HeartPulse,
  Microscope,
  Radar,
  Sparkles,
} from "lucide-react";
import { api } from "../api";
import type { ModalityInfo } from "../types";

interface ModalitySelectorProps {
  value: string;
  onChange: (modality: string) => void;
  disabled?: boolean;
  label?: string;
  helperText?: string;
}

/** Map domain name → icon (fallback to Sparkles) */
const DOMAIN_ICONS: Record<string, FC<{ className?: string }>> = {
  chest: HeartPulse,
  skin: Sparkles,
  retina: Eye,
  brain: Brain,
  bone: Bone,
  ultrasound: Radar,
  pathology: Microscope,
};

/* Grayscale icon-tile backgrounds (ink → mid-gray, one tone per domain) */
const DOMAIN_TILES: Record<string, string> = {
  chest: "#0a0a0a",
  skin: "#161616",
  retina: "#2a2a2a",
  brain: "#333333",
  bone: "#1a1a1a",
  ultrasound: "#404040",
  pathology: "#4d4d4d",
};

const FALLBACK_TILE = DOMAIN_TILES.chest;

export const ModalitySelector: FC<ModalitySelectorProps> = ({
  value,
  onChange,
  disabled = false,
  label = "Imaging Modality",
  helperText = "Select the clinical domain matching your scan",
}) => {
  const [modalities, setModalities] = useState<ModalityInfo[]>([]);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;
    const load = async () => {
      try {
        const res = await api.get<{ modalities: ModalityInfo[] }>("/api/v1/modalities");
        if (!cancelled) setModalities(res.data?.modalities ?? []);
      } catch (e) {
        if (!cancelled) setError(getErrorMessageSafe(e));
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    load();
    return () => {
      cancelled = true;
    };
  }, []);

  // Close on outside click
  useEffect(() => {
    const handler = (e: MouseEvent) => {
      if (open && rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [open]);

  const selected = modalities.find((m) => m.name === value);

  if (loading) {
    return (
      <div ref={rootRef}>
        <FieldLabel text={label} />
        <div className="glass-card flex items-center gap-3 rounded-full px-5 py-3.5">
          <Loader2 className="h-5 w-5 animate-spin text-ink" aria-hidden="true" />
          <span className="text-sm text-ink-500">Loading clinical domains…</span>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div ref={rootRef}>
        <FieldLabel text={label} />
        <div
          className="flex items-center gap-3 rounded-full px-5 py-3.5 text-sm text-ink-700"
          style={{ background: "rgba(51,51,51,0.1)", border: "1px solid rgba(51,51,51,0.35)" }}
          role="alert"
        >
          <X className="h-4 w-4 flex-shrink-0" aria-hidden="true" />
          <span>Failed to load domains: {error}</span>
        </div>
      </div>
    );
  }

  const SelectedIcon = selected ? DOMAIN_ICONS[selected.name] ?? Sparkles : null;

  return (
    <div ref={rootRef}>
      <FieldLabel text={label} />

      {/* Horizontal pill bar (primary selection) */}
      <div role="tablist" aria-label={label} className="flex flex-wrap items-center gap-2">
        {modalities.map((mod) => {
          const Icon = DOMAIN_ICONS[mod.name] ?? Sparkles;
          const active = mod.name === value;
          return (
            <motion.button
              key={mod.name}
              type="button"
              role="tab"
              aria-selected={active}
              disabled={disabled}
              onClick={() => {
                onChange(mod.name);
                setOpen(false);
              }}
              whileTap={{ scale: 0.97 }}
              className={`relative z-10 flex items-center gap-2 rounded-full px-3.5 py-2 text-sm font-medium transition-colors disabled:opacity-40 disabled:cursor-not-allowed ${
                active ? "text-paper" : "text-ink-500 hover:text-ink"
              }`}
              style={{
                background: active ? "transparent" : "rgba(10,10,10,0.02)",
                border: active ? "1px solid transparent" : "1px solid rgba(10,10,10,0.08)",
              }}
            >
              {active && (
                <motion.span
                  layoutId="modality-active-pill"
                  transition={{ type: "spring", stiffness: 400, damping: 34 }}
                  className="absolute inset-0 rounded-full bg-ink shadow-[0_6px_18px_-8px_rgba(0,0,0,0.5)]"
                  aria-hidden="true"
                />
              )}
              <span
                className="relative z-10 flex h-5 w-5 items-center justify-center rounded-full"
                style={active ? { background: "#ffffff", color: "#0a0a0a" } : undefined}
                aria-hidden="true"
              >
                <Icon className="h-3 w-3" />
              </span>
              <span className="relative z-10">{mod.name}</span>
            </motion.button>
          );
        })}
      </div>

      {/* Glass dropdown for detail + search-free browsing */}
      <button
        type="button"
        disabled={disabled}
        onClick={() => !disabled && setOpen(!open)}
        aria-expanded={open}
        aria-haspopup="true"
        className="glass-card mt-3 flex w-full items-center justify-between gap-3 rounded-full px-5 py-3.5 text-left transition-all hover:border-ink/30 disabled:opacity-40 disabled:cursor-not-allowed"
      >
        <div className="flex min-w-0 flex-1 items-center gap-3">
          {SelectedIcon ? (
            <span
              className="flex h-9 w-9 flex-shrink-0 items-center justify-center rounded-full text-paper"
              style={{ background: DOMAIN_TILES[selected?.name ?? "chest"] ?? FALLBACK_TILE }}
            >
              <SelectedIcon className="h-4.5 w-4.5" aria-hidden="true" />
            </span>
          ) : (
            <span className="flex h-9 w-9 flex-shrink-0 items-center justify-center rounded-full bg-ink/5 text-ink-500">
              <Sparkles className="h-4.5 w-4.5" aria-hidden="true" />
            </span>
          )}
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold text-ink">{selected?.display_name ?? "Select a domain"}</p>
            <p className="truncate text-xs text-ink-500">
              {selected ? `${selected.architecture} · ${selected.task_type}` : "Choose clinical modality"}
            </p>
          </div>
        </div>
        <ChevronDown
          className={`h-5 w-5 flex-shrink-0 text-ink-500 transition-transform ${open ? "rotate-180" : ""}`}
          aria-hidden="true"
        />
      </button>

      {/* Glass dropdown panel */}
      <AnimatePresence>
        {open && !disabled && (
          <motion.ul
            role="listbox"
            initial={{ opacity: 0, y: -6, scale: 0.99 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -6, scale: 0.99 }}
            transition={{ duration: 0.16 }}
            className="absolute z-20 mt-2 max-h-72 w-full overflow-auto scrollbar-thin rounded-2xl p-2"
            style={{
              background: "rgba(255,255,255,0.95)",
              backdropFilter: "blur(24px)",
              WebkitBackdropFilter: "blur(24px)",
              border: "1px solid rgba(10,10,10,0.1)",
              boxShadow: "0 24px 48px -24px rgba(0,0,0,0.3)",
            }}
          >
            {modalities.map((mod) => {
              const Icon = DOMAIN_ICONS[mod.name] ?? Sparkles;
              const active = mod.name === value;
              return (
                <li key={mod.name}>
                  <button
                    type="button"
                    role="option"
                    aria-selected={active}
                    onClick={() => {
                      onChange(mod.name);
                      setOpen(false);
                    }}
                    className={`flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition-colors ${
                      active ? "bg-ink/[0.06]" : "hover:bg-ink/5"
                    }`}
                  >
                    <span
                      className="flex h-9 w-9 flex-shrink-0 items-center justify-center rounded-full text-paper"
                      style={{ background: DOMAIN_TILES[mod.name] ?? FALLBACK_TILE }}
                    >
                      <Icon className="h-4.5 w-4.5" aria-hidden="true" />
                    </span>
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-2">
                        <p className="truncate text-sm font-semibold text-ink">{mod.display_name}</p>
                        <span className="badge font-mono text-[10px] text-ink-500 capitalize">{mod.task_type}</span>
                      </div>
                      <p className="truncate text-xs text-ink-500">{mod.description}</p>
                    </div>
                    {active && <Check className="h-4 w-4 flex-shrink-0 text-ink" aria-hidden="true" />}
                  </button>
                </li>
              );
            })}
          </motion.ul>
        )}
      </AnimatePresence>

      {helperText && <p className="mt-2 text-xs text-ink-500">{helperText}</p>}
    </div>
  );
};

/* --- Small helpers --- */

const FieldLabel: FC<{ text: string }> = ({ text }) => (
  <span className="mb-2 block text-xs font-semibold uppercase tracking-wider text-ink-500">{text}</span>
);

function getErrorMessageSafe(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}
