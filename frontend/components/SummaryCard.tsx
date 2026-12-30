import type { SummaryState } from "@/hooks/useAnalysis";

export function SummaryCard({ state }: { state: SummaryState }) {
  return (
    <div className="card summary">
      <h3>Summary</h3>
      {state.status === "loading" && (
        <>
          <span className="muted">Writing the summary…</span>
          <div className="bar" />
          <div className="bar bar-short" />
        </>
      )}
      {state.status === "failed" && <p className="muted">{state.message}</p>}
      {state.status === "ready" && (
        <>
          <p>{state.summary.summary}</p>
          <p><strong>Recommended action: </strong>{state.summary.recommended_action}</p>
          <p className="note">{state.summary.note}</p>
        </>
      )}
    </div>
  );
}
