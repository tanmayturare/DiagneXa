// Axios client pre-configured for the Diagnexa 2.0 backend.
// Override base URL via VITE_API_BASE_URL at build time (defaults to local dev).
import axios, { AxiosError, type AxiosInstance } from "axios";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:7860";

export const api: AxiosInstance = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120_000, // inference can take a while
  headers: { "Content-Type": "multipart/form-data" },
});

// Optional: centralised error normaliser
export function getErrorMessage(err: unknown): string {
  if (axios.isAxiosError(err)) {
    const axiosErr = err as AxiosError<{ detail?: string }>;
    return axiosErr.response?.data?.detail ?? axiosErr.message ?? "Request failed";
  }
  return String(err);
}

export default api;