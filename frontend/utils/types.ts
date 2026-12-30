// The API's JSON, mirroring the response models in ../app.py.

export type Severity = "High" | "Medium" | "None";
export type AlertStatus = "not_needed" | "pending" | "sent" | "failed" | "disabled";

export interface Counts {
  people: number;
  compliant: number;
  in_violation: number;
  too_far: number;
}

export interface Person {
  index: number;
  status: string;
  confidence: number;
  box: [number, number, number, number];
}

export interface Analysis {
  id: number;
  severity: Severity;
  counts: Counts;
  people: Person[];
  annotated_jpeg: string;
  alert_status: AlertStatus;
  processing_ms: number;
}

/** What the summary card shows, from either summary endpoint. */
export interface SummaryText {
  summary: string;
  recommended_action: string;
  note: string;
}

export interface HistoryItem {
  id: number;
  created_at: string;
  image_name: string;
  severity: Severity;
  counts: Counts;
  summary: "automated" | "standard" | "pending";
  alert_status: AlertStatus;
}

export interface AnalysisDetail extends HistoryItem {
  summary_text: string;
  recommended_action: string;
  note: string;
  people: Person[];
}
