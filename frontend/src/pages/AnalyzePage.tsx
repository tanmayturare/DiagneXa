import { type FC, useState, useCallback, useEffect, useRef } from "react";
import { motion } from "framer-motion";
import { ArrowRight, Loader2, AlertCircle, Play } from "lucide-react";
import { toast } from "sonner";
import { api, getErrorMessage } from "../api";
import { ModalitySelector } from "../components/ModalitySelector";
import { UploadDropzone } from "../components/UploadDropzone";
import { AnalysisBentoGrid } from "../components/AnalysisBentoGrid";
import type { PredictionResponse } from "../types";

export const AnalyzePage: FC = () => {
  const [modality, setModality] = useState<string>("chest");
  const [file, setFile] = useState<File | null>(null);
  const [report, setReport] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Data-URL of the original scan for the Grad-CAM side-by-side compare
  const [originalImage, setOriginalImage] = useState<string | null>(null);
  const previewRef = useRef<string | null>(null);

  const handleFileSelect = useCallback((f: File) => {
    setFile(f);
    setError(null);
    setReport(null);
    if (previewRef.current) URL.revokeObjectURL(previewRef.current);
    if (f.type.startsWith("image/")) {
      const url = URL.createObjectURL(f);
      previewRef.current = url;
      setOriginalImage(url);
    } else {
      setOriginalImage(null);
    }
  }, []);

  const handleClear = useCallback(() => {
    setFile(null);
    setReport(null);
    setError(null);
    setOriginalImage(null);
  }, []);

  useEffect(() => {
    return () => {
      if (previewRef.current) URL.revokeObjectURL(previewRef.current);
    };
  }, []);

  const handleAnalyze = async () => {
    if (!file) {
      toast.error("Please select an image first");
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("mc_samples", "10");
      formData.append("enable_gradcam", "true");

      const response = await api.post<PredictionResponse>(`/api/v1/predict/${modality}`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });

      if (response.data.status === "success") {
        setReport(response.data);
        toast.success("Analysis complete");
      } else {
        throw new Error("Unexpected response status");
      }
    } catch (err) {
      const msg = getErrorMessage(err);
      setError(msg);
      toast.error(msg);
    } finally {
      setLoading(false);
    }
  };

  const canAnalyze = file !== null && !loading;

  return (
    <div className="space-y-8">
      {/* Header */}
      <motion.header
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
        className="space-y-3"
      >
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="font-display text-3xl font-extrabold tracking-tight sm:text-4xl">
            <span className="text-gradient">Cognitive Diagnostics</span>
          </h1>
        </div>
        <p className="max-w-2xl text-sm leading-relaxed text-ink-500">
          Upload a medical scan, select the clinical domain, and run multimodal AI classification with
          uncertainty quantification, OOD gatekeeping and Grad-CAM explainability.
        </p>
      </motion.header>

      {/* Configuration */}
      <motion.section
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, delay: 0.06 }}
        className="glass-card grid gap-6 p-5 sm:p-6 lg:grid-cols-[1fr_1.4fr]"
        aria-labelledby="config-heading"
      >
        <h2 id="config-heading" className="sr-only">
          Analysis Configuration
        </h2>
        <div>
          <ModalitySelector
            value={modality}
            onChange={setModality}
            disabled={loading}
            label="Imaging Modality"
            helperText="Choose the clinical domain that matches your scan"
          />
        </div>
        <div>
          <span className="mb-2 block text-xs font-semibold uppercase tracking-wider text-ink-500">
            Scan Input
          </span>
          <UploadDropzone
            onFileSelect={handleFileSelect}
            onClear={handleClear}
            selectedFile={file}
            disabled={loading}
            isAnalyzing={loading}
            accept={[".png", ".jpg", ".jpeg", ".dcm"]}
            maxSizeBytes={50 * 1024 * 1024}
          />
        </div>
      </motion.section>

      {/* Action bar */}
      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5, delay: 0.12 }}
        className="glass-card flex flex-wrap items-center gap-4 p-4"
      >
        <button
          type="button"
          onClick={handleAnalyze}
          disabled={!canAnalyze}
          className="btn-primary min-w-[180px] flex-1 sm:flex-none"
          aria-busy={loading}
        >
          {loading ? (
            <>
              <Loader2 className="h-4.5 w-4.5 animate-spin" aria-hidden="true" />
              Running Inference…
            </>
          ) : (
            <>
              <Play className="h-4.5 w-4.5" aria-hidden="true" />
              Run Analysis
            </>
          )}
        </button>

        {file && !loading && (
          <button type="button" onClick={handleClear} className="btn-ghost">
            <ArrowRight className="h-4 w-4 rotate-180" aria-hidden="true" />
            Reset
          </button>
        )}

        {loading && (
          <div className="flex items-center gap-2 text-xs text-ink-700">
            <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            <span>Neural pipeline active — this can take 10–30s…</span>
          </div>
        )}
      </motion.div>

      {/* Results */}
      <section aria-labelledby="results-heading">
        <h2 id="results-heading" className="sr-only">
          Analysis Results
        </h2>
        <AnalysisBentoGrid report={report} loading={loading} error={error} originalImage={originalImage} />
      </section>

      {/* Research disclaimer */}
      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ duration: 0.5, delay: 0.2 }}
        className="flex items-start gap-3 rounded-2xl border border-ink/15 bg-ink/[0.03] p-4"
      >
        <AlertCircle className="mt-0.5 h-5 w-5 flex-shrink-0 text-ink-700" aria-hidden="true" />
        <div className="text-sm text-ink-700">
          <p className="font-semibold text-ink">Research Use Only</p>
          <p className="mt-0.5 text-xs leading-relaxed">
            Diagnexa 2.0 is a research prototype. Outputs are for academic exploration and must not be used for
            clinical decision-making without independent validation by qualified medical professionals.
          </p>
        </div>
      </motion.div>
    </div>
  );
};
