"use client";

import { useState } from "react";
import type { History } from "@/lib/data";
import { formatDate } from "@/lib/format";

type Row = History["anomalies"][number] & { rank: number };
type Column = "date" | "score" | "rank";

const COLUMNS: [Column, string][] = [["date", "Date"], ["score", "Score"], ["rank", "0–100"]];

export default function AnomalyLog({ rows, firstDay, lastDay }: { rows: Row[]; firstDay: string; lastDay: string }) {
  const [from, setFrom] = useState("");
  const [to, setTo] = useState("");
  const [sort, setSort] = useState<{ by: Column; down: boolean }>({ by: "date", down: true });

  const found = rows
    .filter((r) => (!from || r.date >= from) && (!to || r.date <= to))
    .sort((a, b) => {
      const order = a[sort.by] < b[sort.by] ? -1 : a[sort.by] > b[sort.by] ? 1 : 0;
      return (sort.down ? -order : order) || (a.date < b.date ? 1 : -1);
    });

  return (
    <section className="card fill">
      <div className="heading">
        <div>
          <h2>Anomaly log</h2>
          <p className="note">Days with a score in the top 5% of all days up to then. 0–100 is the rank in the past year.</p>
        </div>
        <div className="filters">
          <label>From <input type="date" value={from} min={firstDay} max={to || lastDay} onChange={(e) => setFrom(e.target.value)} /></label>
          <label>To <input type="date" value={to} min={from || firstDay} max={lastDay} onChange={(e) => setTo(e.target.value)} /></label>
          {(from || to) && <button onClick={() => { setFrom(""); setTo(""); }}>Clear</button>}
        </div>
      </div>
      <div className="rows" tabIndex={0} role="region" aria-label="Anomalies">
        <table className="log">
          <thead>
            <tr>
              {COLUMNS.map(([key, name]) => (
                <th key={key} aria-sort={sort.by === key ? (sort.down ? "descending" : "ascending") : undefined}>
                  <button onClick={() => setSort({ by: key, down: sort.by === key ? !sort.down : true })}>
                    {name}<span aria-hidden="true">{sort.by === key ? (sort.down ? " ↓" : " ↑") : ""}</span>
                  </button>
                </th>
              ))}
              <th>Top drivers</th>
            </tr>
          </thead>
          <tbody>
            {found.map((r) => (
              <tr key={r.date}>
                <td>{formatDate(r.date)}</td>
                <td>{r.score.toFixed(2)}</td>
                <td>{r.rank}</td>
                <td>{r.drivers.map(([name, share]) => `${name} (${share}%)`).join(" · ")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note count" aria-live="polite">{found.length ? `${found.length} ${found.length === 1 ? "day" : "days"}` : "No anomalies between these dates"}</p>
    </section>
  );
}
