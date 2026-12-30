import type { Analysis, AnalysisDetail, HistoryItem } from "@/utils/types";

const counts = { people: 2, compliant: 1, in_violation: 1, too_far: 0 };
const people: Analysis["people"] = [
  { index: 1, status: "compliant", confidence: 0.91, box: [0, 0, 10, 10] },
  { index: 2, status: "missing helmet", confidence: 0.8, box: [20, 0, 30, 10] },
];

export const analysis: Analysis = {
  id: 7, severity: "High", counts, people,
  annotated_jpeg: "data:image/jpeg;base64,AAAA", alert_status: "sent", processing_ms: 640,
};
export const summary = {
  summary: "One worker has no helmet.", recommended_action: "Verify on site.", note: "Automated summary.",
};
export const historyItem: HistoryItem = {
  id: 7, created_at: "2026-11-25T13:00:00Z", image_name: "site.jpg", severity: "High", counts,
  summary: "automated", alert_status: "sent",
};
export const detail: AnalysisDetail = {
  ...historyItem, people, summary_text: "Saved summary text.", recommended_action: "Fix it.", note: "Automated summary.",
};
