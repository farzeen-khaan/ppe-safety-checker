import { useReducer } from "react";
import { analyzePhoto, errorMessage, writeSummary } from "@/utils/api";
import { resizePhoto } from "@/utils/resizePhoto";
import type { Analysis, SummaryText } from "@/utils/types";

export type SummaryState =
  | { status: "loading" }
  | { status: "ready"; summary: SummaryText }
  | { status: "failed"; message: string };

export interface AnalysisState {
  checking: boolean;
  error: string | null;
  result: { analysis: Analysis; summary: SummaryState } | null;
}

type Action =
  | { type: "started" }
  | { type: "analysed"; analysis: Analysis }
  | { type: "summary"; summary: SummaryState }
  | { type: "failed"; message: string }
  | { type: "cleared" };

const initial: AnalysisState = { checking: false, error: null, result: null };

export function reducer(state: AnalysisState, action: Action): AnalysisState {
  switch (action.type) {
    case "started":
      return { ...state, checking: true, error: null };
    case "analysed":
      return { ...state, result: { analysis: action.analysis, summary: { status: "loading" } } };
    case "summary":
      return { ...state, checking: false, result: state.result && { ...state.result, summary: action.summary } };
    case "failed":
      return { ...state, checking: false, error: action.message };
    case "cleared":
      return { ...state, error: null };
  }
}

/**
 * One photo, two calls: the verdicts show as soon as the first returns, the summary when the second does.
 * If only the summary fails, the verdicts stay on screen.
 */
export function useAnalysis(onSaved: () => void) {
  const [state, dispatch] = useReducer(reducer, initial);

  async function analyse(photo: File) {
    dispatch({ type: "started" });
    let analysis: Analysis;
    try {
      analysis = await analyzePhoto(await resizePhoto(photo));
    } catch (error) {
      dispatch({ type: "failed", message: errorMessage(error) });
      return;
    }
    dispatch({ type: "analysed", analysis });
    try {
      dispatch({ type: "summary", summary: { status: "ready", summary: await writeSummary(analysis.id) } });
    } catch (error) {
      dispatch({ type: "summary", summary: { status: "failed", message: errorMessage(error) } });
    }
    onSaved();
  }

  return { ...state, analyse, clearError: () => dispatch({ type: "cleared" }) };
}
