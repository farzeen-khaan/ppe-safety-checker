import type { ReactNode } from "react";
import { countsText, verdictText } from "@/utils/format";
import type { Counts, Person, Severity } from "@/utils/types";

interface Props {
  severity: Severity;
  counts: Counts;
  people: Person[];
  children?: ReactNode; // shown between the counts and the table: the annotated photo
}

/** Severity, counts and the per-person table. Used for a new result and for a row opened from History. */
export function Verdicts({ severity, counts, people, children }: Props) {
  return (
    <>
      <div className="badges">
        {counts.people === 0 ? (
          <span className="badge badge-grey">No workers detected</span>
        ) : (
          <>
            <span className={`badge sev-${severity}`}>Severity: {severity}</span>
            {counts.too_far > 0 && <span className="badge badge-grey">{counts.too_far} not checked</span>}
          </>
        )}
      </div>
      <p className="counts">{countsText(counts)}</p>
      {children}
      {people.length > 0 && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr><th>#</th><th>Verdict</th><th>Confidence</th></tr>
            </thead>
            <tbody>
              {people.map((person) => (
                <tr key={person.index}>
                  <td>{person.index}</td>
                  <td>{verdictText(person.status)}</td>
                  <td>{person.confidence.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
