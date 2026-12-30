import type { Analysis, AnalysisDetail, HistoryItem, SummaryText } from "./types";

/** Calls the API and turns any failure into an Error whose message can be shown to the user. */
async function request<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Could not reach the server. Check your connection and try again.");
  }
  const body = await response.json().catch(() => null);
  if (response.ok && body !== null) return body as T;

  if (typeof body?.detail === "string") throw new Error(body.detail);
  if (Array.isArray(body?.detail)) throw new Error("The request was not valid.");
  if (response.status === 413) throw new Error("The photo is too large. Try a smaller photo.");
  throw new Error(`Something went wrong (HTTP ${response.status}). Try again.`);
}

export function analyzePhoto(photo: File): Promise<Analysis> {
  const body = new FormData();
  body.append("photo", photo);
  return request("/api/analyze", { method: "POST", body });
}

export const writeSummary = (id: number) =>
  request<SummaryText>(`/api/analyses/${id}/summary`, { method: "POST" });

export const fetchHistory = () => request<HistoryItem[]>("/api/history?limit=50");

export const fetchAnalysis = (id: number) => request<AnalysisDetail>(`/api/analyses/${id}`);

export const errorMessage = (error: unknown) =>
  error instanceof Error ? error.message : "Something went wrong. Try again.";
