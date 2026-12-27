"use client";

import { type PointerEvent, useState } from "react";
import { areaColor, formatDate, monthName } from "@/lib/format";
import { pointerX, useReading, useWidth } from "@/lib/useWidth";
import Tooltip, { type Tip } from "./Tooltip";

const ROW = 24;
const LEGEND = [["calm", "Calm"], ["normal", "Normal, from 40"], ["elevated", "Elevated, from 90"], ["high", "High, over 95"]];

export default function AreaStrip({ dates, areas }: { dates: string[]; areas: Record<string, (number | null)[]> }) {
  const [ref, width] = useWidth();
  const [tip, setTip] = useState<Tip | null>(null);

  const names  = Object.keys(areas);
  const left   = width < 560 ? 92 : 112;
  const cell   = (width - left) / dates.length;
  const gap    = cell > 6 ? 2 : 0;
  const height = names.length * ROW + 24;
  const months = dates.flatMap((date, i) =>
    (i ? date.slice(0, 7) !== dates[i - 1].slice(0, 7) : Number(date.slice(8)) < 8) ? [{ i, name: monthName(date) }] : []);
  const leave = useReading(ref, () => setTip(null));
  const read = (e: PointerEvent<SVGSVGElement>) => {
    const index = Math.floor((pointerX(e) - left) / cell);
    setTip(index < 0 || index >= dates.length ? null : { x: left + index * cell, index });
  };

  return (
    <section className="card">
      <div className="heading">
        <div>
          <h2>Stress by area, last 3 months</h2>
          <p className="note">Each column is one trading day</p>
        </div>
        <ul className="legend">
          {LEGEND.map(([level, name]) => <li key={level}><i style={{ background: `var(--area-${level})` }} />{name}</li>)}
        </ul>
      </div>
      <div ref={ref} className="chart" style={{ height }}>
        {width > 0 && (
          <svg
            width={width} height={height} role="img" tabIndex={0} aria-label="Stress by area for each day. Use the arrow keys to read each day."
            onPointerDown={read}
            onPointerMove={read}
            onPointerLeave={leave}
            onBlur={() => setTip(null)}
            onKeyDown={(e) => {
              const move = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
              if (!move) return;
              e.preventDefault();
              const index = Math.max(0, Math.min(dates.length - 1, tip ? tip.index + move : dates.length - 1));
              setTip({ x: left + index * cell, index });
            }}
          >
            {names.map((name, r) => (
              <g key={name}>
                <text x={0} y={r * ROW + 16}>{name}</text>
                {areas[name].map((level, i) => (
                  <rect key={dates[i]} x={left + i * cell} y={r * ROW} width={cell - gap + (gap ? 0 : 0.3)} height={ROW - 3} rx={gap} fill={areaColor(level)} />
                ))}
              </g>
            ))}
            {months.map((m) => <text key={m.i} x={left + m.i * cell} y={height - 4}>{m.name}</text>)}
            {tip && <rect x={tip.x - gap / 2} y={0} width={cell} height={names.length * ROW - 3} fill="none" stroke="var(--foreground)" />}
          </svg>
        )}
        {tip && (
          <Tooltip x={tip.x} width={width} title={formatDate(dates[tip.index])}
            rows={names.map((name) => [name, areas[name][tip.index]?.toFixed(0) ?? "no data"])} />
        )}
      </div>
    </section>
  );
}
