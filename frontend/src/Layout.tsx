import { type FC, type ReactNode } from "react";
import { Navbar } from "./components/Navbar";

interface LayoutProps {
  children: ReactNode;
}

export const Layout: FC<LayoutProps> = ({ children }) => (
  <div className="relative min-h-screen overflow-x-hidden">
    {/* Ambient grayscale ink orbs (decorative, non-interactive) */}
    <div className="pointer-events-none fixed inset-0 -z-10 overflow-hidden" aria-hidden="true">
      <div
        className="float-drift absolute -top-40 right-[-10%] h-[38rem] w-[38rem] rounded-full opacity-70 blur-3xl"
        style={{ background: "radial-gradient(circle, rgba(10,10,10,0.10), transparent 62%)" }}
      />
      <div
        className="float-drift-slow absolute top-1/3 left-[-12%] h-[34rem] w-[34rem] rounded-full opacity-60 blur-3xl"
        style={{ background: "radial-gradient(circle, rgba(10,10,10,0.07), transparent 62%)" }}
      />
      <div
        className="float-drift absolute bottom-[-15%] right-1/4 h-[30rem] w-[30rem] rounded-full opacity-50 blur-3xl"
        style={{ background: "radial-gradient(circle, rgba(51,51,51,0.08), transparent 62%)" }}
      />
      {/* Faint grid overlay */}
      <div
        className="absolute inset-0 opacity-[0.5]"
        style={{
          backgroundImage:
            "linear-gradient(rgba(10,10,10,0.05) 1px, transparent 1px), linear-gradient(90deg, rgba(10,10,10,0.05) 1px, transparent 1px)",
          backgroundSize: "56px 56px",
          maskImage: "radial-gradient(ellipse 70% 60% at 50% 0%, black, transparent)",
        }}
      />
    </div>

    <div className="flex min-h-screen flex-col">
      <Navbar />
      <main className="w-full flex-1 px-4 py-8 md:py-12">
        <div className="mx-auto w-full max-w-7xl">{children}</div>
      </main>
      <footer className="border-t border-ink/10 px-4 py-5 text-center text-xs text-ink-500">
        Diagnexa 2.0 · Multi-Modal Medical Imaging AI · Research prototype — not for clinical use.
      </footer>
    </div>
  </div>
);
