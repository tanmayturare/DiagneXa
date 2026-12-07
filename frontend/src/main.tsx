import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import { Toaster } from "sonner";
import { Layout } from "./Layout";
import { LandingPage } from "./pages/LandingPage";
import { AnalyzePage } from "./pages/AnalyzePage";
import { ModalitiesPage } from "./pages/ModalitiesPage";
import { SettingsPage } from "./SettingsPage";
import "./index.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <BrowserRouter>
      <Routes>
        {/* Standalone full-bleed editorial landing */}
        <Route path="/" element={<LandingPage />} />

        {/* Console routes — rendered inside the floating obsidian Navbar layout */}
        <Route path="/analyze" element={<Layout><AnalyzePage /></Layout>} />
        <Route path="/modalities" element={<Layout><ModalitiesPage /></Layout>} />
        <Route path="/settings" element={<Layout><SettingsPage /></Layout>} />

        {/* Back-compat: old root console path redirects to /analyze */}
        <Route path="/home" element={<Navigate to="/analyze" replace />} />
      </Routes>
      <Toaster
        position="top-right"
        toastOptions={{
          classNames: {
            toast: "animate-slide-down",
            description: "text-sm",
          },
        }}
      />
    </BrowserRouter>
  </React.StrictMode>
);
