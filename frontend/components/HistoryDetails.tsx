import { useEffect, useRef, useState } from "react";
import { errorMessage, fetchAnalysis } from "@/utils/api";
import { pakistanTime } from "@/utils/format";
import type { AnalysisDetail } from "@/utils/types";
import { SummaryCard } from "./SummaryCard";
import { Verdicts } from "./Verdicts";

export function HistoryDetails({ id }: { id: number }) {
  const [detail, setDetail] = useState<AnalysisDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let current = true; // false once another row is opened: a late answer is then ignored
    fetchAnalysis(id)
      .then((loaded) => current && setDetail(loaded))
      .catch((problem) => current && setError(errorMessage(problem)));
    return () => {
      current = false;
    };
  }, [id]);

  useEffect(() => {
    if (detail) box.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [detail]);

  if (!detail) return <p className="muted details">{error ?? "Loading…"}</p>;

  const { summary_text, recommended_action, note } = detail;
  return (
    <div className="stack details" ref={box}>
      <div className="card">
        <h3>Analysis #{detail.id} · {detail.image_name} · {pakistanTime(detail.created_at)} PKT</h3>
        <Verdicts severity={detail.severity} counts={detail.counts} people={detail.people} />
      </div>
      <SummaryCard state={{ status: "ready", summary: { summary: summary_text, recommended_action, note } }} />
    </div>
  );
}
