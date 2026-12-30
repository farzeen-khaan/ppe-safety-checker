import { useState } from "react";
import { alertLabel, pakistanTime, shortName } from "@/utils/format";
import type { HistoryItem } from "@/utils/types";
import { HistoryDetails } from "./HistoryDetails";

interface Props {
  rows: HistoryItem[] | null;
  error: string | null;
  reload: () => void;
}

function noteText({ rows, error }: Props): string {
  if (error) return error;
  if (!rows) return "Loading…";
  if (!rows.length) return "No analyses yet.";
  const count = rows.length === 1 ? "1 analysis" : `${rows.length} most recent analyses, newest first`;
  return `${count}. Select a row for details.`;
}

export function History(props: Props) {
  const [openId, setOpenId] = useState<number | null>(null);

  return (
    <section className="history">
      <div className="row-head">
        <h2>History</h2>
        <button className="ghost" type="button" onClick={props.reload}>Refresh</button>
      </div>
      <p className="muted">{noteText(props)}</p>
      <div className="card table-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th><th>Time (PKT)</th><th>Photo</th><th className="wide">People</th><th>In violation</th>
              <th className="wide">Not checked</th><th>Severity</th><th className="wide">Summary</th>
              <th className="wide">Alert</th>
            </tr>
          </thead>
          <tbody>
            {props.rows?.map((row) => (
              <tr
                key={row.id}
                className="clickable"
                tabIndex={0}
                onClick={() => setOpenId(row.id)}
                onKeyDown={(event) => event.key === "Enter" && setOpenId(row.id)}
              >
                <td>{row.id}</td>
                <td>{pakistanTime(row.created_at)}</td>
                <td title={row.image_name}>{shortName(row.image_name)}</td>
                <td className="wide">{row.counts.people}</td>
                <td>{row.counts.in_violation}</td>
                <td className="wide">{row.counts.too_far}</td>
                <td><span className={`badge sev-${row.severity}`}>{row.severity}</span></td>
                <td className="wide">{row.summary}</td>
                <td className="wide">{alertLabel(row.alert_status)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {/* The key gives each analysis a fresh component, so one row's details never show under another. */}
      {openId !== null && <HistoryDetails key={openId} id={openId} />}
    </section>
  );
}
