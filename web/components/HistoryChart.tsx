"use client";

import { type PointerEvent, useMemo, useState } from "react";
import type { History, Level } from "@/lib/data";
import { formatDate, LEVELS, monthName, rankInPastYear } from "@/lib/format";
import { pointerX, useReading, useWidth } from "@/lib/useWidth";
import Tooltip, { type Tip } from "./Tooltip";

const RANGES = [["Quarter", 63], ["1 year", 252], ["5 years", 1260], ["Since 2008", Infinity]] as const;
const LEFT = 30;

type Props = Pick<History, "dates" | "score" | "line" | "ordinary"> & { anomalies: string[]; level: Level };

export default function HistoryChart({ dates, score, line, ordinary, anomalies, level }: Props) {
  const [ref, width, height] = useWidth();
  const [range, setRange] = useState(1);
  const [tip, setTip] = useState<Tip | null>(null);
  const flagged = useMemo(() => new Set(anomalies), [anomalies]);

  const count = Math.min(RANGES[range][1], dates.length);
  const start = dates.length - count;
  const long = count > 300;

  const chart = useMemo(() => {
    const scores = score.slice(start), lines = line.slice(start);
    const top = Math.max(...scores, ...lines.map((v) => v ?? 0)) * 1.06;
    const x = (i: number) => LEFT + (i / (count - 1)) * (width - LEFT - 8);
    const y = (v: number) => height - 24 - (v / top) * (height - 34);
    const path = (values: (number | null)[]) => values
      .map((v, i) => (v === null ? "" : `${i && values[i - 1] !== null ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`)).join("");

    const ticks: { x: number; name: string }[] = [];
    for (let i = 1; i < count; i++) {
      const date = dates[start + i], before = dates[start + i - 1], size = long ? 4 : 7;
      if (date.slice(0, size) === before.slice(0, size)) continue;
      if (x(i) - (ticks.at(-1)?.x ?? -99) > 58 && x(i) < width - 30) ticks.push({ x: x(i), name: long ? date.slice(0, 4) : monthName(date) });
    }
    const dots = scores.flatMap((v, i) => (flagged.has(dates[start + i]) ? [{ x: x(i), y: y(v) }] : []));
    const levels = Array.from({ length: Math.floor(top) + 1 }, (_, i) => i);
    return { x, y, levels, ticks, dots, scorePath: path(scores), linePath: path(lines), ordinaryPath: path(ordinary.slice(start)), last: scores[count - 1] };
  }, [dates, score, line, ordinary, flagged, start, count, long, width, height]);

  const point = (i: number) => {
    const index = Math.max(0, Math.min(count - 1, i));
    setTip({ x: chart.x(index), index: start + index });
  };
  const leave = useReading(ref, () => setTip(null));
  const read = (e: PointerEvent<SVGSVGElement>) => point(Math.round(((pointerX(e) - LEFT) / (width - LEFT - 8)) * (count - 1)));

  return (
    <section className="card history">
      <div className="heading">
        <div>
          <h2>Risk score</h2>
          <p className="note">How unusual each day was. The overview ranks this score from 0 to 100.</p>
        </div>
        <div className="buttons">
          {RANGES.map(([name], i) => (
            <button key={name} aria-pressed={i === range} onClick={() => { setRange(i); setTip(null); }}>{name}</button>
          ))}
        </div>
      </div>
      <div ref={ref} className="chart">
        {width > 0 && height > 0 && (
          <svg
            width={width} height={height} role="img" tabIndex={0} aria-label="Risk score over time. Use the arrow keys to read each day."
            onPointerDown={read}
            onPointerMove={read}
            onPointerLeave={leave}
            onBlur={() => setTip(null)}
            onKeyDown={(e) => {
              const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
              if (!step) return;
              e.preventDefault();
              point(tip ? tip.index - start + step : count - 1);
            }}
          >
            {chart.levels.map((v) => (
              <g key={v}>
                <line x1={LEFT} x2={width} y1={chart.y(v)} y2={chart.y(v)} stroke="var(--grid)" />
                <text x={0} y={chart.y(v) + 4}>{v}</text>
              </g>
            ))}
            <path d={chart.ordinaryPath} fill="none" stroke="var(--calm)" strokeWidth={1.5} />
            <path d={chart.linePath} fill="none" stroke="var(--faint)" strokeWidth={1.5} strokeDasharray="5 4" />
            <path d={chart.scorePath} fill="none" stroke="var(--mark)" strokeWidth={long ? 1 : 1.6} strokeLinejoin="round" />
            {chart.dots.map((d) => <circle key={d.x} cx={d.x} cy={d.y} r={long ? 2 : 3.5} fill="var(--high)" />)}
            <circle cx={chart.x(count - 1)} cy={chart.y(chart.last)} r={4.5} fill={LEVELS[level].color} stroke="var(--card)" strokeWidth={2} />
            {chart.ticks.map((t) => <text key={t.x} x={t.x} y={height - 4}>{t.name}</text>)}
            {tip && <line x1={tip.x} x2={tip.x} y1={6} y2={chart.y(0)} stroke="var(--mark)" />}
          </svg>
        )}
        {tip && (
          <Tooltip x={tip.x} width={width} title={formatDate(dates[tip.index])} rows={[
            ["Risk score", score[tip.index].toFixed(2)],
            ["Past-year rank", tip.index < 251 ? "too early" : `${rankInPastYear(score, tip.index)} / 100`],
            ["Ordinary day", ordinary[tip.index]?.toFixed(2) ?? "none yet"],
            ["Anomaly line", line[tip.index]?.toFixed(2) ?? "none yet"],
          ]} />
        )}
      </div>
      <ul className="legend">
        <li><i className="stroke" style={{ background: "var(--mark)" }} />Risk score</li>
        <li><i className="stroke" style={{ background: "var(--calm)" }} />Ordinary day</li>
        <li><i className="stroke" style={{ background: "var(--faint)" }} />Anomaly line</li>
        <li><i className="dot" style={{ background: "var(--high)" }} />Anomaly</li>
      </ul>
    </section>
  );
}
