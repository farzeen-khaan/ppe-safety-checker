import { useEffect, useState, type ChangeEvent, type FormEvent } from "react";
import type { AnalysisState } from "@/hooks/useAnalysis";
import { ALERT_SENTENCE } from "@/utils/format";

interface Props extends AnalysisState {
  onAnalyse: (photo: File) => void;
  onPhotoChange: () => void;
}

function statusText({ checking, error, result }: AnalysisState): string {
  if (error) return error;
  if (checking && result?.summary.status !== "loading") return "Checking each worker…";
  if (!result) return "";
  const { id, processing_ms, alert_status } = result.analysis;
  const saved = `Saved as analysis #${id} in ${(processing_ms / 1000).toFixed(1)} s.`;
  return [saved, ALERT_SENTENCE[alert_status], checking && "Writing the summary…"].filter(Boolean).join(" ");
}

export function PhotoForm({ onAnalyse, onPhotoChange, ...state }: Props) {
  const [photo, setPhoto] = useState<{ file: File; url: string } | null>(null);

  // Free the previous preview's memory when the photo changes or the page closes.
  useEffect(() => () => {
    if (photo) URL.revokeObjectURL(photo.url);
  }, [photo]);

  function choose(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return; // the file dialog was cancelled: keep the current photo
    setPhoto({ file, url: URL.createObjectURL(file) });
    onPhotoChange();
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    if (photo) onAnalyse(photo.file);
  }

  return (
    <form className="card" onSubmit={submit}>
      <h2>Site photo</h2>
      <label className="drop">
        <input type="file" accept="image/jpeg,image/png,image/webp" onChange={choose} disabled={state.checking} />
        <span>{photo?.file.name ?? "Choose a JPG, PNG or WEBP photo"}</span>
      </label>
      {/* A local blob: URL, so next/image has nothing to optimise. */}
      {/* eslint-disable-next-line @next/next/no-img-element */}
      {photo && <img className="preview" src={photo.url} alt="Selected photo" />}
      <button className="primary" type="submit" disabled={!photo || state.checking}>Analyse</button>
      <div className={state.error ? "status error" : "status"} role="status" aria-live="polite">
        {statusText(state)}
      </div>
    </form>
  );
}
