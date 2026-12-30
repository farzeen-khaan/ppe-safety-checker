import { useCallback, useEffect, useState } from "react";
import { errorMessage, fetchHistory } from "@/utils/api";
import type { HistoryItem } from "@/utils/types";

/** The shared log: loaded once when the page opens, and again whenever `reload` is called. */
export function useHistory() {
  const [rows, setRows] = useState<HistoryItem[] | null>(null); // null until the first load
  const [error, setError] = useState<string | null>(null);

  const reload = useCallback(async () => {
    try {
      setRows(await fetchHistory());
      setError(null);
    } catch (problem) {
      setError(errorMessage(problem));
    }
  }, []);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- state changes only after the fetch resolves
    void reload();
  }, [reload]);

  return { rows, error, reload };
}
