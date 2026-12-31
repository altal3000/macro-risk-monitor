"use client";

import { useState } from "react";
import type { Period, Today } from "@/lib/data";
import { LEVELS } from "@/lib/format";
import LevelScale from "./LevelScale";
import Panel from "./Panel";
import ScoreSpread from "./ScoreSpread";
import TrendLine from "./TrendLine";

const PERIODS: [Period, string, string][] = [
  ["quarter", "Quarter", "the past quarter"],
  ["year", "1 year", "the past year"],
  ["five_years", "5 years", "the past 5 years"],
  ["all", "Since 2008", "days since 2008"],
];

// Trading days in each period, as in src/export_web.py
const DAYS: Record<Period, number> = { quarter: 63, year: 252, five_years: 1260, all: Infinity };

type Props = { index: Today["index"]; score: number; scores: number[]; dates: string[]; signalCount: number };

export default function RiskIndex({ index, score, scores, dates, signalCount }: Props) {
  const [selected, setSelected] = useState(1);
  const [showLine, setShowLine] = useState(false);
  const [explain, setExplain] = useState(false);
  const [period, , phrase] = PERIODS[selected];
  const { value, level, recent } = index[period];
  const { name, color } = LEVELS[level];
  const periodScores = scores.slice(-Math.min(DAYS[period], scores.length));
  const typical = [...periodScores].sort((a, b) => a - b)[Math.floor(periodScores.length / 2)];
  // "Above 0%" and "above 100%" read badly, so the calmest and the most unusual day are named
  const extreme = value === 0 && score <= Math.min(...periodScores) ? "lowest"
    : value === 100 && score >= Math.max(...periodScores) ? "highest" : null;
  const place = extreme ? `the ${extreme} ${period === "all" ? "since 2008" : `of ${phrase}`}` : `above ${value}% of ${phrase}`;
  const swapLabel = showLine ? "Show scale" : "Show last 30 days";
  return (
    <section className="card index">
      <div>
        <h2 className="titled">
          Market disruption risk
          <button className="info" onClick={() => setExplain(true)} aria-haspopup="dialog" aria-label="How this number is made" title="How this number is made">?</button>
        </h2>
        <p className="note">How unusual energy markets are today, compared with:</p>
        <div className="periods">
          {PERIODS.map(([key, label], i) => (
            <button key={key} aria-pressed={i === selected} onClick={() => setSelected(i)}>{label}</button>
          ))}
        </div>
      </div>
      <div aria-live="polite">
        <div className="figure">
          <b>{value}</b>
          <span>/ 100</span>
          <strong style={{ color }}>{name}</strong>
        </div>
        <div className="summary">
          <p className="meaning">
            Score {score.toFixed(2)}, {place}
          </p>
          <button className="swap" onClick={() => setShowLine(!showLine)} aria-label={swapLabel} title={swapLabel}>
            <svg width={18} height={18} viewBox="0 0 18 18" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              {showLine ? <path d="M2 6h14v6H2zM8 6v6M12.5 6v6" /> : <path d="M2 13l4-5 4 3 6-7" />}
            </svg>
          </button>
        </div>
      </div>
      <div className="view">
        {showLine ? <TrendLine values={recent} dates={dates} color={color} /> : <LevelScale value={value} level={level} />}
      </div>
      {explain && (
        <Panel title="How this number is made" onClose={() => setExplain(false)}>
          <ol className="steps">
            <li>
              <h3>Look at {signalCount} signals</h3>
              <p>After each trading day: oil, gas, energy stocks, market fear and the economy.</p>
            </li>
            <li>
              <h3>Score the day: {score.toFixed(2)}</h3>
              <p>The score rises when signals are far from their last 3 months, and when the mix of signals is unusual. Both count about equally. An ordinary day scores about {typical.toFixed(1)}.</p>
            </li>
            <li>
              <h3>Compare it with {phrase}: {value} out of 100</h3>
              <p>{extreme === "lowest" ? `This is ${place}, so no day had a lower score.` : `${value}% of ${phrase} had a lower score. These are the bars left of today.`}</p>
              <ScoreSpread scores={periodScores} today={score} color="var(--mark)" />
            </li>
          </ol>
        </Panel>
      )}
    </section>
  );
}
