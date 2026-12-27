"use client";

import { useState } from "react";
import type { Today } from "@/lib/data";
import { areaColor, areaLevel, LEVELS, position } from "@/lib/format";
import AreaHistory from "./AreaHistory";
import Panel from "./Panel";
import SignalLine from "./SignalLine";

type Props = Pick<Today, "areas" | "details"> & { year: Record<string, (number | null)[]>; dates: string[] };

const QUARTER = 63; // trading days

function Level({ value }: { value: number }) {
  const { name, color } = LEVELS[areaLevel(value)!];
  return <span style={{ color }}>{name}</span>;
}

export default function Areas({ areas, details, year, dates }: Props) {
  const [open, setOpen] = useState<string | null>(null);
  return (
    <section>
      <h2>Stress by area</h2>
      <p className="note">0 to 100, compared with each area&apos;s own past year. The bars show the last 3 months. Open an area for its signals.</p>
      <ul className="areas">
        {Object.entries(areas).map(([name, value]) => {
          const recent = year[name].slice(-QUARTER);
          return (
            <li key={name}>
              <button className="card" onClick={() => setOpen(name)} aria-haspopup="dialog">
                <h3>{name}</h3>
                <b>{value}</b>
                <Level value={value} />
                <svg viewBox={`0 0 ${recent.length * 3} 40`} preserveAspectRatio="none" aria-hidden="true">
                  {recent.map((v, i) => {
                    const height = Math.max(1.5, ((v ?? 0) / 100) * 40);
                    return <rect key={i} x={i * 3} y={40 - height} width={2} height={height} fill={areaColor(v)} />;
                  })}
                </svg>
              </button>
            </li>
          );
        })}
      </ul>
      {open && (
        <Panel title={open} onClose={() => setOpen(null)}>
          <p className="reading"><b>{areas[open]}</b> <Level value={areas[open]} /></p>
          <AreaHistory area={open} values={year[open]} dates={dates} />
          <h3>{details[open].length > 1 ? "Signals" : "Signal"}, last 3 months</h3>
          <ul className="signals">
            {details[open].map((s) => (
              <li key={s.name}>
                <span>{s.name}<small>{position(s).replace("its 3-month ", "")}</small></span>
                <SignalLine values={s.recent} />
                <b>{s.value}</b>
              </li>
            ))}
          </ul>
          <p className="note">The dashed line is the 3-month average.</p>
        </Panel>
      )}
    </section>
  );
}
