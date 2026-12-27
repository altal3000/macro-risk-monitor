"use client";

import { type PointerEvent, useState } from "react";
import { areaLevel, formatDate, LEVELS, monthName } from "@/lib/format";
import { pointerX, useReading, useWidth } from "@/lib/useWidth";

const HEIGHT = 170;
const LEFT = 30;
const BOTTOM = HEIGHT - 22;
const BANDS = [["calm", 0, 40], ["normal", 40, 90], ["elevated", 90, 95], ["high", 95, 100]] as const;

// One area over the past year, on the levels it is graded by
export default function AreaHistory({ area, values, dates }: { area: string; values: (number | null)[]; dates: string[] }) {
  const [ref, width] = useWidth();
  const [hovered, setHovered] = useState<number | null>(null);
  const last = values.length - 1;
  const x = (i: number) => LEFT + (i / last) * (width - LEFT - 6);
  const y = (v: number) => 6 + (1 - v / 100) * (BOTTOM - 6);
  const months = dates.flatMap((d, i) => (i && monthName(d) !== monthName(dates[i - 1]) ? [i] : []));
  const every = width < 480 ? 3 : 1;
  const shown = hovered ?? last;
  const level = areaLevel(values[shown]);
  const leave = useReading(ref, () => setHovered(null));
  const read = (e: PointerEvent<SVGSVGElement>) => {
    const position = (pointerX(e) - LEFT) / (width - LEFT - 6);
    setHovered(Math.max(0, Math.min(last, Math.round(position * last))));
  };

  return (
    <div>
      <p className="note">
        {hovered === null ? "Past year" : `${formatDate(dates[shown])}: ${values[shown] === null ? "no data" : Math.round(values[shown]!)}${level ? `, ${LEVELS[level].name}` : ""}`}
      </p>
      <div ref={ref} className="chart" style={{ height: HEIGHT }}>
        {width > 0 && (
          <svg
            width={width} height={HEIGHT} role="img" aria-label={`${area} over the past year, 0 to 100`}
            onPointerDown={read}
            onPointerMove={read}
            onPointerLeave={leave}
          >
            {BANDS.map(([name, from, to]) => (
              <rect key={name} x={LEFT} width={width - LEFT} y={y(to)} height={y(from) - y(to)} fill={`var(--area-${name})`} opacity={0.22} />
            ))}
            {[0, 40, 90].map((v) => <text key={v} x={0} y={y(v) + 4}>{v}</text>)}
            <line x1={LEFT} x2={width} y1={y(0)} y2={y(0)} stroke="var(--grid)" />
            <path
              d={values.map((v, i) => (v === null ? "" : `${i && values[i - 1] !== null ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`)).join("")}
              fill="none" stroke="var(--mark)" strokeWidth={1.4} strokeLinejoin="round"
            />
            {months.filter((i, n) => n % every === 0 && x(i) < width - 26).map((i) => <text key={i} x={x(i)} y={HEIGHT - 4}>{monthName(dates[i])}</text>)}
            {hovered !== null && <line x1={x(hovered)} x2={x(hovered)} y1={6} y2={BOTTOM} stroke="var(--mark)" />}
          </svg>
        )}
      </div>
    </div>
  );
}
