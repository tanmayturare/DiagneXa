import { type FC } from "react";
import { LandingNavbar } from "../components/landing/LandingNavbar";
import { LandingHero } from "../components/landing/LandingHero";
import { LandingDomains } from "../components/landing/LandingDomains";
import { LandingPipeline } from "../components/landing/LandingPipeline";
import { LandingApi } from "../components/landing/LandingApi";
import { LandingSafety } from "../components/landing/LandingSafety";
import { LandingAccess } from "../components/landing/LandingAccess";
import { LandingFinalCta } from "../components/landing/LandingFinalCta";
import { LandingFooter } from "../components/landing/LandingFooter";

/**
 * Standalone full-bleed editorial landing page.
 * Enforces its own crisp paper (#ffffff) canvas so the grayscale editorial
 * theme never leaks into the /analyze /modalities /settings console routes,
 * which render inside <Layout> with their own chrome.
 */
export const LandingPage: FC = () => (
  <div className="relative min-h-screen bg-paper">
    <LandingNavbar />
    <main className="pt-16">
      <LandingHero />
      <LandingDomains />
      <LandingPipeline />
      <LandingApi />
      <LandingSafety />
      <LandingAccess />
      <LandingFinalCta />
    </main>
    <LandingFooter />
  </div>
);
