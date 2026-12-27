import type { Level } from "@/lib/data";
import { LEVELS } from "@/lib/format";

const SEGMENTS: { level: Level; from: number; to: number }[] = [
  { level: "calm", from: 0, to: 40 },
  { level: "normal", from: 40, to: 90 },
  { level: "elevated", from: 90, to: 95 },
  { level: "high", from: 95, to: 100 },
];

// The risk number on a true 0 to 100 scale, coloured by level
export default function LevelScale({ value, level }: { value: number; level: Level }) {
  return (
    <div className="levels">
      <div className="scale" role="img" aria-label={`${value} out of 100, ${LEVELS[level].name}`}>
        {SEGMENTS.map((s) => (
          <span key={s.level} style={{ left: `${s.from}%`, width: `${s.to - s.from}%`, background: `var(--area-${s.level})` }} />
        ))}
        <i style={{ left: `${value}%` }} />
      </div>
      <ul className="legend">
        {SEGMENTS.map((s) => (
          <li key={s.level} aria-current={s.level === level || undefined}>
            <i style={{ background: `var(--area-${s.level})` }} />{LEVELS[s.level].name}
            <small>{s.from}–{s.to}</small>
          </li>
        ))}
      </ul>
    </div>
  );
}
