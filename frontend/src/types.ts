// Strict TypeScript interfaces mirroring the backend API contract
// (src/api/main.py + src/routing/router.py)

/** Response from GET /health */
export interface HealthResponse {
  status: string;
  timestamp: string;
  active_modalities: string[];
  device: string;
  version: string;
}

/** Single modality entry from GET /api/v1/modalities */
export interface ModalityInfo {
  name: string;
  display_name: string;
  description: string;
  architecture: string;
  task_type: "multilabel" | "multiclass" | "ordinal";
  classes: string[];
}

/** Response from GET /api/v1/modalities */
export interface ModalitiesResponse {
  modalities: ModalityInfo[];
}

/** Uncertainty block — null when MC-Dropout is disabled */
export interface UncertaintyInfo {
  epistemic: number[] | null;
  aleatoric: number[] | null;
  confidence_score: number[] | null;
  predictive_entropy: number[] | null;
}

/** OOD detection status */
export interface OodStatus {
  is_ood: boolean;
  score: number;
  threshold: number;
  method: string;
  confidence: number;
}

/** Single top-prediction row — shape varies by task_type */
export interface TopPrediction {
  class?: string;
  grade?: string;
  probability: number;
}

/**
 * Prediction dict: keys are class names mapping to probabilities,
 * plus optional meta keys depending on task type.
 */
export interface PredictionsDict {
  [className: string]: number | string | TopPrediction[] | undefined;
  top_predictions?: TopPrediction[];
  predicted_class?: string;
  confidence?: number;
  predicted_grade?: number;
  grade_name?: string;
}

/** Faithfulness block — always null from the API for now */
export interface FaithfulnessInfo {
  score: number;
  details: Record<string, unknown>;
}

/** Full response from POST /api/v1/predict/{modality} */
export interface PredictionResponse {
  status: "success" | "error";
  modality: string;
  file_hash: string;
  file_hash_sha256: string;
  predictions: PredictionsDict;
  top_predictions: TopPrediction[];
  uncertainty: UncertaintyInfo | null;
  ood_status: OodStatus;
  faithfulness: FaithfulnessInfo | null;
  gradcam_base64: string | null;
  timestamp: string;
}

/** Form fields sent to POST /api/v1/predict/{modality} */
export interface PredictRequest {
  file: File;
  mc_samples: number;
  enable_gradcam: boolean;
}

/** Backend 4xx/5xx error body */
export interface ApiError {
  detail: string;
}

/**
 * Normalize the Grad-CAM image string to an <img src>.
 * The backend already returns a full data URI ("data:image/png;base64,…" —
 * see router.py _generate_heatmap_overlay). Guard against double-prefixing.
 */
export function toImageSrc(gradcamBase64: string | null): string | null {
  if (!gradcamBase64) return null;
  return gradcamBase64.startsWith("data:") ? gradcamBase64 : `data:image/png;base64,${gradcamBase64}`;
}

/** Convenience: access a class probability from a PredictionsDict */
export function classProbability(dict: PredictionsDict, className: string): number {
  const v = dict[className];
  return typeof v === "number" ? v : 0;
}