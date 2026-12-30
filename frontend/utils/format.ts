import type { AlertStatus, Counts } from "./types";

/** Same rule as the API's shorten_name: keep the start, the end of the name and the extension. */
export function shortName(name: string, max = 28): string {
  if (name.length <= max) return name;
  const dot = name.lastIndexOf(".");
  const extension = dot > 0 && name.length - dot <= 6 ? name.slice(dot) : "";
  const stem = name.slice(0, name.length - extension.length);
  const room = max - extension.length - 1;
  const tail = Math.min(8, Math.floor(room / 3));
  return stem.slice(0, room - tail) + "…" + (tail ? stem.slice(-tail) : "") + extension;
}

/** A UTC timestamp in Pakistan time, e.g. "25 Nov, 18:00". */
export const pakistanTime = (utc: string) =>
  new Date(utc).toLocaleString("en-GB", {
    timeZone: "Asia/Karachi", day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit",
  });

export const verdictText = (status: string) =>
  status === "too far to judge" ? "Not checked (too far)" : status.charAt(0).toUpperCase() + status.slice(1);

export function countsText({ people, compliant, in_violation, too_far }: Counts): string {
  if (!people) return "Try a closer or clearer photo of the site.";
  return `${people} ${people === 1 ? "person" : "people"}: ${compliant} compliant, ` +
    `${in_violation} in violation, ${too_far} too far to judge`;
}

export const ALERT_SENTENCE: Record<AlertStatus, string> = {
  sent: "A Discord alert was sent.",
  failed: "The Discord alert could not be sent; it is recorded in the log.",
  disabled: "Alerts are off, so no Discord alert was sent.",
  pending: "",
  not_needed: "",
};

export const alertLabel = (status: AlertStatus) =>
  status === "disabled" ? "not sent (alerts off)" : status.replace("_", " ");
