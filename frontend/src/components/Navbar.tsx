import { type FC, useState, useEffect } from "react";
import { motion } from "framer-motion";
import { useLocation, useNavigate } from "react-router-dom";
import { Scan, Brain, Settings2, Globe, Menu, X } from "lucide-react";
import { api } from "../api";
import type { HealthResponse } from "../types";

const NAV_ITEMS = [
  { path: "/analyze", label: "Analyze", icon: Scan },
  { path: "/modalities", label: "Modalities", icon: Brain },
  { path: "/settings", label: "Settings", icon: Settings2 },
] as const;

export const Navbar: FC = () => {
  const [mobileOpen, setMobileOpen] = useState(false);
  const navigate = useNavigate();
  const location = useLocation();

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [domainCount, setDomainCount] = useState<number | null>(null);

  // Poll /health for the status pulse dot
  useEffect(() => {
    let cancelled = false;

    const check = async () => {
      try {
        const res = await api.get<HealthResponse>("/health");
        if (!cancelled) {
          setHealth(res.data);
          setHealthError(false);
          setDomainCount(res.data.active_modalities?.length ?? null);
        }
      } catch (e) {
        if (!cancelled) {
          setHealth(null);
          setHealthError(true);
          setDomainCount(null);
        }
      }
    };

    check();
    const id = window.setInterval(check, 30_000);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, []);

  const online = health !== null && !healthError;
  const statusLabel = online ? "API Online" : "API Offline";
  const displayDomains = domainCount ?? 7;
  const activePath = location.pathname;

  return (
    <header className="sticky top-4 z-50 px-4">
      {/* Floating frosted-glass pill bar */}
      <div className="mx-auto w-full max-w-4xl">
        <div className="glass-pill flex items-center justify-between gap-3 px-3 py-2.5 md:px-4">
          {/* Brand */}
          <button
            type="button"
            onClick={() => navigate("/")}
            className="group flex items-center gap-2.5 rounded-full px-2 py-1.5"
            aria-label="Diagnexa home"
          >
            <span className="relative flex h-9 w-9 items-center justify-center rounded-full bg-ink text-paper ring-1 ring-ink/10">
              <Scan className="h-4.5 w-4.5" aria-hidden="true" />
            </span>
            <span className="hidden font-display text-sm font-bold tracking-tight text-ink sm:block">
              Diagnexa
            </span>
            <span className="hidden font-mono text-[10px] text-ink-300 md:block">v2.0</span>
          </button>

          {/* Desktop tab indicator */}
          <nav className="hidden items-center gap-1 md:flex" aria-label="Primary">
            {NAV_ITEMS.map(({ path, label, icon: Icon }) => {
              const active = activePath === path;
              return (
                <button
                  key={path}
                  type="button"
                  onClick={() => navigate(path)}
                  className={`relative flex items-center gap-2 rounded-full px-4 py-2 text-sm font-medium transition-colors ${
                    active ? "text-paper" : "text-ink-500 hover:text-ink"
                  }`}
                  aria-current={active ? "page" : undefined}
                >
                  {active && (
                    <motion.span
                      layoutId="nav-active-pill"
                      transition={{ type: "spring", stiffness: 380, damping: 32 }}
                      className="absolute inset-0 rounded-full bg-ink shadow-[0_6px_18px_-6px_rgba(0,0,0,0.4)]"
                      aria-hidden="true"
                    />
                  )}
                  <Icon className="relative z-10 h-4 w-4" aria-hidden="true" />
                  <span className="relative z-10">{label}</span>
                </button>
              );
            })}
          </nav>

          {/* Right cluster: health pulse + domain badge */}
          <div className="flex items-center gap-2.5">
            <span className="badge hidden items-center gap-2 sm:inline-flex" title="Active clinical domains">
              <Globe className="h-3.5 w-3.5 text-ink-500" aria-hidden="true" />
              <span className="font-mono text-[11px] text-ink-700">{displayDomains} Clinical Domains</span>
            </span>

            <span
              className="inline-flex items-center gap-2 rounded-full px-3 py-1.5 text-[11px] font-semibold"
              style={{
                background: online ? "rgba(10,10,10,0.9)" : "rgba(51,51,51,0.12)",
                color: online ? "#fff" : "#333",
                border: `1px solid ${online ? "#0a0a0a" : "rgba(51,51,51,0.35)"}`,
              }}
              role="status"
              aria-live="polite"
            >
              <span className="relative flex h-2 w-2" aria-hidden="true">
                {online && (
                  <span
                    className="absolute inline-flex h-full w-full animate-ping rounded-full opacity-50"
                    style={{ background: "#ffffff" }}
                  />
                )}
                <span
                  className="relative inline-flex h-2 w-2 rounded-full"
                  style={{
                    background: online ? "#fff" : "#333",
                    boxShadow: online ? "0 0 8px rgba(255,255,255,0.9)" : "none",
                  }}
                />
              </span>
              {statusLabel}
            </span>

            {/* Mobile menu toggle */}
            <button
              type="button"
              onClick={() => setMobileOpen(!mobileOpen)}
              className="rounded-full p-2 text-ink-500 hover:bg-ink/5 md:hidden"
              aria-expanded={mobileOpen}
              aria-controls="mobile-menu"
              aria-label={mobileOpen ? "Close menu" : "Open menu"}
            >
              {mobileOpen ? <X className="h-4 w-4" aria-hidden="true" /> : <Menu className="h-4 w-4" aria-hidden="true" />}
            </button>
          </div>
        </div>

        {/* Mobile dropdown */}
        {mobileOpen && (
          <motion.nav
            id="mobile-menu"
            initial={{ opacity: 0, y: -8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.18 }}
            className="glass-pill absolute inset-x-0 top-full mt-2 flex flex-col gap-1 p-2 md:hidden"
            aria-label="Primary mobile"
          >
            {NAV_ITEMS.map(({ path, label, icon: Icon }) => {
              const active = activePath === path;
              return (
                <button
                  key={path}
                  type="button"
                  onClick={() => {
                    navigate(path);
                    setMobileOpen(false);
                  }}
                  className={`flex items-center gap-3 rounded-full px-4 py-3 text-sm font-medium ${
                    active ? "bg-ink text-paper" : "text-ink-500 hover:bg-ink/5 hover:text-ink"
                  }`}
                  aria-current={active ? "page" : undefined}
                >
                  <Icon className="h-4 w-4" aria-hidden="true" />
                  {label}
                </button>
              );
            })}
          </motion.nav>
        )}
      </div>
    </header>
  );
};
