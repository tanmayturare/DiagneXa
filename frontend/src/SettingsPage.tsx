import { type FC, useState, useEffect, useCallback } from "react";
import { motion } from "framer-motion";
import { Server, Database, Save, CheckCircle, Loader2, AlertCircle, Cpu, Shield, Activity, Github } from "lucide-react";
import { toast } from "sonner";
import { HealthResponse } from "./types";
import { api, getErrorMessage } from "./api";

const API_DEFAULT = "http://localhost:7860";

export const SettingsPage: FC = () => {
  const [apiBaseUrl, setApiBaseUrl] = useState<string>(import.meta.env.VITE_API_BASE_URL ?? API_DEFAULT);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [checking, setChecking] = useState(false);
  const [saved, setSaved] = useState(false);
  const [lastError, setLastError] = useState<string | null>(null);

  const checkHealth = useCallback(async () => {
    setChecking(true);
    setLastError(null);
    try {
      const res = await api.get<HealthResponse>("/health", {
        baseURL: apiBaseUrl,
      });
      setHealth(res.data);
    } catch (e) {
      setHealth(null);
      setLastError(getErrorMessage(e));
    } finally {
      setChecking(false);
    }
  }, [apiBaseUrl]);

  useEffect(() => {
    checkHealth();
  }, [checkHealth]);

  const handleSave = () => {
    toast.info("Session URL updated. Persist across reloads via VITE_API_BASE_URL in .env", { duration: 5000 });
    setSaved(true);
    setTimeout(() => setSaved(false), 3000);
  };

  return (
    <div className="max-w-3xl space-y-8">
      <motion.header
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
      >
        <h1 className="font-display text-3xl font-extrabold tracking-tight sm:text-4xl">
          <span className="text-gradient">Configuration</span>
        </h1>
        <p className="mt-2 text-sm text-ink-500">Manage the Diagnexa API bridge and live system telemetry</p>
      </motion.header>

      {/* API Configuration */}
      <motion.section
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, delay: 0.05 }}
        className="glass-card p-5 sm:p-6"
        aria-labelledby="api-config-heading"
      >
        <h2 id="api-config-heading" className="mb-4 flex items-center gap-2.5 text-base font-bold text-ink">
          <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-ink text-paper">
            <Database className="h-4.5 w-4.5" aria-hidden="true" />
          </span>
          API Endpoint
        </h2>

        <div className="space-y-3">
          <div>
            <label htmlFor="api-base-url" className="mb-1.5 block text-xs font-semibold uppercase tracking-wider text-ink-500">
              Backend Base URL
            </label>
            <div className="flex gap-2">
              <input
                id="api-base-url"
                type="url"
                value={apiBaseUrl}
                onChange={(e) => setApiBaseUrl(e.target.value)}
                className="input flex-1"
                placeholder={API_DEFAULT}
              />
              <button type="button" onClick={handleSave} className="btn-primary whitespace-nowrap">
                <Save className="h-4 w-4" aria-hidden="true" />
                Save
              </button>
            </div>
            <p className="mt-2 text-xs text-ink-500">
              Default: <code className="rounded bg-ink/5 px-1.5 py-0.5 font-mono text-[11px] text-ink-700">{API_DEFAULT}</code>
              — override at build time via{" "}
              <code className="rounded bg-ink/5 px-1.5 py-0.5 font-mono text-[11px] text-ink-700">VITE_API_BASE_URL</code>
            </p>
          </div>

          {saved && (
            <div className="badge-success px-3 py-2.5">
              <CheckCircle className="h-4 w-4" aria-hidden="true" />
              Configuration saved for this session
            </div>
          )}
        </div>
      </motion.section>

      {/* Backend Health */}
      <motion.section
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, delay: 0.1 }}
        className="glass-card p-5 sm:p-6"
        aria-labelledby="backend-health-heading"
      >
        <div className="mb-4 flex items-center justify-between">
          <h2 id="backend-health-heading" className="flex items-center gap-2.5 text-base font-bold text-ink">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl bg-ink/90 text-paper">
              <Server className="h-4.5 w-4.5" aria-hidden="true" />
            </span>
            Live Telemetry
          </h2>
          <button type="button" onClick={checkHealth} disabled={checking} className="btn-ghost text-xs" aria-busy={checking}>
            <Loader2 className={`h-4 w-4 ${checking ? "animate-spin" : ""}`} aria-hidden="true" />
            {checking ? "Checking" : "Re-check"}
          </button>
        </div>

        {checking ? (
          <div className="flex items-center gap-3 p-4 text-sm text-ink-500">
            <Loader2 className="h-5 w-5 animate-spin text-ink" aria-hidden="true" />
            Querying backend health…
          </div>
        ) : health ? (
          <div className="space-y-4">
            <div className="flex items-center gap-3 rounded-2xl p-4" style={{ background: "rgba(10,10,10,0.9)", border: "1px solid rgba(10,10,10,0.9)" }}>
              <span className="relative flex h-3 w-3">
                <span className="absolute inline-flex h-full w-full animate-ping rounded-full opacity-50" style={{ background: "rgba(255,255,255,0.7)" }} />
                <span className="relative inline-flex h-3 w-3 rounded-full" style={{ background: "#fff", boxShadow: "0 0 8px rgba(255,255,255,0.9)" }} />
              </span>
              <div>
                <p className="text-sm font-bold text-paper">Backend Online · v{health.version}</p>
                <p className="mt-0.5 font-mono text-[11px] text-paper/60">{apiBaseUrl} · {health.device}</p>
              </div>
            </div>

            <dl className="grid grid-cols-2 gap-3">
              <StatTile label="Status" value={health.status} icon={CheckCircle} accent="#0a0a0a" />
              <StatTile label="Compute Device" value={health.device} icon={Cpu} accent="#333333" />
              <StatTile label="Active Domains" value={String(health.active_modalities.length)} icon={Activity} accent="#6b6b6b" />
              <StatTile label="API Version" value={health.version} icon={Shield} accent="#b5b5b5" />
            </dl>

            <details>
              <summary className="cursor-pointer text-xs font-semibold text-ink">
                Active clinical domains
              </summary>
              <ul className="mt-3 flex flex-wrap gap-2">
                {health.active_modalities.map((m) => (
                  <li key={m} className="badge font-mono text-[11px] capitalize text-ink-700">{m}</li>
                ))}
              </ul>
            </details>
          </div>
        ) : (
          <div className="flex items-start gap-3 rounded-2xl p-4" style={{ background: "rgba(10,10,10,0.05)", border: "1.5px dashed rgba(10,10,10,0.35)" }}>
            <AlertCircle className="mt-0.5 h-5 w-5 flex-shrink-0 text-ink" aria-hidden="true" />
            <div>
              <p className="text-sm font-bold text-ink">Backend Unreachable</p>
              <p className="mt-1 text-xs text-ink-500">
                Could not connect to <code className="rounded bg-ink/5 px-1.5 py-0.5 font-mono text-[11px] text-ink-700">{apiBaseUrl}</code>.
                {lastError ? ` ${lastError}` : " Ensure FastAPI is running on port 7860."}
              </p>
            </div>
          </div>
        )}
      </motion.section>

      {/* About */}
      <motion.section
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, delay: 0.15 }}
        className="glass-card p-5 sm:p-6"
      >
        <h2 className="mb-4 text-base font-bold text-ink">Platform</h2>
        <dl className="space-y-2.5 text-sm">
          <Row label="Frontend" value="React 19 · TypeScript · Vite 7" />
          <Row label="Animation" value="Framer Motion · Spring entrances · Scanline" />
          <Row label="Styling" value="Tailwind CSS v4 · Grayscale Glass" />
          <Row label="Icons" value="Lucide React" />
          <Row label="Notifications" value="Sonner" />
          <Row label="Routing" value="React Router 7" />
        </dl>
        <div className="mt-5 flex items-center justify-between border-t pt-4 text-xs text-ink-500" style={{ borderColor: "rgba(10,10,10,0.1)" }}>
          <span>Diagnexa 2.0 — Multi-Modal Medical Imaging AI</span>
          <a
            href="https://github.com"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 text-ink-500 transition-colors hover:text-ink"
          >
            <Github className="h-3.5 w-3.5" aria-hidden="true" />
            Repository
          </a>
        </div>
      </motion.section>
    </div>
  );
};

const StatTile: FC<{ label: string; value: string; icon: FC<{ className?: string }>; accent: string }> = ({ label, value, icon: Icon, accent }) => (
  <div className="rounded-xl p-3" style={{ background: "rgba(10,10,10,0.03)", border: "1px solid rgba(10,10,10,0.08)" }}>
    <div className="flex items-center gap-2">
      <div className="flex h-7 w-7 items-center justify-center rounded-lg text-paper" style={{ background: accent }}>
        <Icon className="h-3.5 w-3.5" aria-hidden="true" />
      </div>
      <dt className="text-[10px] font-semibold uppercase tracking-widest text-ink-500">{label}</dt>
    </div>
    <dd className="mt-1.5 font-mono text-sm text-ink">{value}</dd>
  </div>
);

const Row: FC<{ label: string; value: string }> = ({ label, value }) => (
  <div className="flex items-center justify-between">
    <dt className="text-ink-500">{label}</dt>
    <dd className="font-medium text-ink">{value}</dd>
  </div>
);
