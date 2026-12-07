import { type FC, type CSSProperties, useState, useCallback, useRef, DragEvent, ChangeEvent } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Upload, X, FileImage, ShieldCheck, Crosshair } from "lucide-react";
import { toast } from "sonner";

interface UploadDropzoneProps {
  accept?: string[];
  maxSizeBytes?: number;
  onFileSelect: (file: File) => void;
  onClear?: () => void;
  selectedFile?: File | null;
  /** Show the animated diagnostic scan beam */
  isAnalyzing?: boolean;
  disabled?: boolean;
  className?: string;
  showPreview?: boolean;
}

const DEFAULT_ACCEPT = [".png", ".jpg", ".jpeg", ".dcm"];
const DEFAULT_MAX_SIZE = 50 * 1024 * 1024;

export const UploadDropzone: FC<UploadDropzoneProps> = ({
  accept = DEFAULT_ACCEPT,
  maxSizeBytes = DEFAULT_MAX_SIZE,
  onFileSelect,
  onClear,
  selectedFile,
  isAnalyzing = false,
  disabled = false,
  className = "",
  showPreview = true,
}) => {
  const [dragActive, setDragActive] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const acceptAttr = accept.join(",");

  const validateFile = useCallback(
    (file: File): string | null => {
      const ext = "." + file.name.split(".").pop()?.toLowerCase();
      if (!accept.includes(ext)) {
        return `Unsupported file type: ${ext}. Allowed: ${accept.join(", ")}`;
      }
      if (file.size > maxSizeBytes) {
        const maxMB = Math.round(maxSizeBytes / (1024 * 1024));
        return `File too large (${(file.size / (1024 * 1024)).toFixed(1)} MB). Maximum: ${maxMB} MB`;
      }
      return null;
    },
    [accept, maxSizeBytes]
  );

  const handleFile = useCallback(
    (file: File) => {
      const error = validateFile(file);
      if (error) {
        toast.error(error);
        return;
      }
      onFileSelect(file);
      if (showPreview && file.type.startsWith("image/")) {
        setPreviewUrl(URL.createObjectURL(file));
      }
    },
    [onFileSelect, showPreview, validateFile]
  );

  const clearFile = useCallback(() => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
    onClear?.();
  }, [onClear, previewUrl]);

  const handleDrag = useCallback(
    (e: DragEvent) => {
      e.preventDefault();
      e.stopPropagation();
      if (!disabled) setDragActive(e.type === "dragenter" || e.type === "dragover");
    },
    [disabled]
  );

  const handleDrop = useCallback(
    (e: DragEvent) => {
      e.preventDefault();
      e.stopPropagation();
      setDragActive(false);
      if (disabled) return;
      const file = e.dataTransfer.files[0];
      if (file) handleFile(file);
    },
    [disabled, handleFile]
  );

  const handleChange = useCallback(
    (e: ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (file) handleFile(file);
    },
    [handleFile]
  );

  const openFileDialog = () => fileInputRef.current?.click();

  const showPreviewImg = showPreview && previewUrl !== null && selectedFile?.type.startsWith("image/") === true;

  /* --- Selected-file state (with preview + scan beam) --- */
  if (selectedFile) {
    return (
      <div className={className}>
        <div className="glass-card p-4">
          <div className="flex flex-col gap-4 sm:flex-row sm:items-center">
            {/* Preview / icon tile */}
            <div className="relative flex-shrink-0">
              {showPreviewImg ? (
                <div className="group relative h-40 w-40 overflow-hidden rounded-xl ring-1 ring-ink/10 sm:h-48 sm:w-48">
                  <img
                    src={previewUrl!}
                    alt={selectedFile.name}
                    className="h-full w-full object-cover"
                    style={{ filter: "contrast(1.05) saturate(0)" }}
                  />
                  {/* Corner brackets */}
                  <CornerBrackets />
                  {/* Animated diagnostic scan beam while analyzing */}
                  <AnimatePresence>
                    {isAnalyzing && (
                      <motion.div
                        key="scan-beam"
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 1 }}
                        exit={{ opacity: 0 }}
                        transition={{ duration: 0.3 }}
                        className="absolute inset-0 overflow-hidden rounded-xl"
                        aria-hidden="true"
                      >
                        <div className="scan-beam" />
                        <div
                          className="pointer-events-none absolute inset-0"
                          style={{ background: "radial-gradient(ellipse at center, transparent 55%, rgba(10,10,10,0.12))" }}
                        />
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>
              ) : (
                <div className="flex h-40 w-40 items-center justify-center rounded-xl bg-ink/5 ring-1 ring-ink/10 sm:h-48 sm:w-48">
                  <FileImage className="h-10 w-10 text-ink-500" aria-hidden="true" />
                </div>
              )}
            </div>

            {/* Details + PHI badge */}
            <div className="flex min-w-0 flex-1 flex-col gap-3">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <p className="truncate text-sm font-semibold text-ink">{selectedFile.name}</p>
                  <p className="mt-0.5 text-xs text-ink-500">
                    {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB · {selectedFile.type || "DICOM / Image"}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={clearFile}
                  disabled={disabled || isAnalyzing}
                  className="rounded-full p-2 text-ink-500 transition-colors hover:bg-ink/5 hover:text-ink disabled:opacity-40 disabled:cursor-not-allowed"
                  aria-label={`Remove ${selectedFile.name}`}
                >
                  <X className="h-4 w-4" aria-hidden="true" />
                </button>
              </div>

              {/* DICOM privacy badge */}
              <span className="badge-success">
                <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
                In-Memory PHI Scrubbing Active
              </span>

              {isAnalyzing && (
                <div className="flex items-center gap-2 text-xs text-ink-700">
                  <Crosshair className="h-4 w-4 animate-pulse" aria-hidden="true" />
                  <span>Running diagnostic inference…</span>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    );
  }

  /* --- Empty dropzone state --- */
  return (
    <div className={className}>
      <input
        ref={fileInputRef}
        type="file"
        accept={acceptAttr}
        onChange={handleChange}
        disabled={disabled || isAnalyzing}
        className="sr-only"
        id="file-upload"
        aria-describedby="dropzone-hint"
      />

      <motion.label
        htmlFor="file-upload"
        onDragEnter={handleDrag}
        onDragLeave={handleDrag}
        onDragOver={handleDrag}
        onDrop={handleDrop}
        onClick={openFileDialog}
        whileHover={disabled || isAnalyzing ? undefined : { y: -1 }}
        className="glass-card relative flex cursor-pointer flex-col items-center justify-center gap-4 overflow-hidden p-8 text-center transition-shadow sm:p-10"
        style={{
          boxShadow: dragActive ? "0 0 0 1px rgba(10,10,10,0.5), 0 0 48px -8px rgba(10,10,10,0.3)" : undefined,
        }}
        aria-label="Upload medical image"
      >
        {/* Corner brackets */}
        <CornerBrackets glow={dragActive} />

        {(disabled || isAnalyzing) && <div className="absolute inset-0 bg-ink/40" />}

        <div className="relative z-10 flex flex-col items-center gap-3 text-center">
          <motion.div
            whileHover={dragActive ? { scale: 1.06 } : {}}
            className="flex h-16 w-16 items-center justify-center rounded-2xl bg-ink text-paper"
            style={{
              boxShadow: dragActive ? "0 0 32px rgba(10,10,10,0.5)" : "0 0 24px rgba(10,10,10,0.15)",
            }}
          >
            <Upload className="h-7 w-7" aria-hidden="true" />
          </motion.div>

          <div>
            <p className="text-base font-semibold text-ink">
              {dragActive ? "Release to scan" : "Drop medical scan, or click to browse"}
            </p>
            <p id="dropzone-hint" className="mt-1 text-xs text-ink-500">
              {accept.map((a) => a.toUpperCase()).join(" · ")} · max {Math.round(maxSizeBytes / (1024 * 1024))} MB
            </p>
          </div>

          {/* PHI scrubbing badge */}
          <span className="badge-success">
            <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
            In-Memory PHI Scrubbing Active
          </span>
        </div>
      </motion.label>
    </div>
  );
};

/* Four L-shaped corner brackets, optional ink glow */
const CornerBrackets: FC<{ glow?: boolean }> = ({ glow = false }) => {
  const color = glow ? "#0a0a0a" : "rgba(10,10,10,0.35)";
  const filter = glow ? "drop-shadow(0 0 6px rgba(10,10,10,0.6))" : undefined;

  const corner: CSSProperties = {
    position: "absolute",
    width: "1.25rem",
    height: "1.25rem",
    borderStyle: "solid",
    borderWidth: 0,
    transition: "border-color 0.2s",
    filter,
  };

  const variants: Array<{ pos: CSSProperties; border: CSSProperties }> = [
    { pos: { top: "10px", left: "10px" }, border: { borderTopWidth: 2, borderLeftWidth: 2, borderColor: color } },
    { pos: { top: "10px", right: "10px" }, border: { borderTopWidth: 2, borderRightWidth: 2, borderColor: color } },
    { pos: { bottom: "10px", left: "10px" }, border: { borderBottomWidth: 2, borderLeftWidth: 2, borderColor: color } },
    { pos: { bottom: "10px", right: "10px" }, border: { borderBottomWidth: 2, borderRightWidth: 2, borderColor: color } },
  ];

  return (
    <>
      {variants.map((v, i) => (
        <span key={i} aria-hidden="true" style={{ ...corner, ...v.pos, ...v.border }} />
      ))}
    </>
  );
};
