import type { AnalysisState } from "@/hooks/useAnalysis";
import { SummaryCard } from "./SummaryCard";
import { Verdicts } from "./Verdicts";

export function AnalysisResult({ analysis, summary }: NonNullable<AnalysisState["result"]>) {
  return (
    <>
      <div className="card">
        <Verdicts severity={analysis.severity} counts={analysis.counts} people={analysis.people}>
          {/* A data: URL from the API, so next/image has nothing to optimise. */}
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            className="annotated"
            src={analysis.annotated_jpeg}
            alt="Photo with each worker boxed: green compliant, red violation, grey not checked"
          />
        </Verdicts>
      </div>
      <SummaryCard state={summary} />
    </>
  );
}
