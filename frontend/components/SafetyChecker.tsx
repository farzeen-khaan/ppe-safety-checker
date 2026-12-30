"use client";

import { useAnalysis } from "@/hooks/useAnalysis";
import { useHistory } from "@/hooks/useHistory";
import { AnalysisResult } from "./AnalysisResult";
import { History } from "./History";
import { PhotoForm } from "./PhotoForm";

/** The interactive part of the page. It owns the state that the form, the result and History share. */
export function SafetyChecker() {
  const history = useHistory();
  const analysis = useAnalysis(history.reload);

  return (
    <>
      <div className="layout">
        <PhotoForm
          checking={analysis.checking}
          error={analysis.error}
          result={analysis.result}
          onAnalyse={analysis.analyse}
          onPhotoChange={analysis.clearError}
        />
        <div className="stack">
          {analysis.result ? (
            <AnalysisResult {...analysis.result} />
          ) : (
            <div className="empty">
              <strong>No photo analysed yet</strong>
              Choose a site photo and press Analyse. Verdicts appear here first, then the summary.
            </div>
          )}
        </div>
      </div>
      <History {...history} />
    </>
  );
}
