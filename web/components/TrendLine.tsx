"use client";

import { type PointerEvent, useState } from "react";
import { formatDate } from "@/lib/format";
import { pointerX, useReading, useWidth } from "@/lib/useWidth";

const HEIGHT = 72;
const BOTTOM = HEIGHT - 20;

// The risk number over the last weeks, always on the full 0 to 100 scale
export default function TrendLine({ values, dates, color }: { values: number[]; dates: string[]; color: string }) {
  const [ref, width] = useWidth();
  const [hovered, setHovered] = useState<number | null>(null);
  const last = values.length - 1;
  const x = (i: number) => 2 + (i / last) * (width - 8);
  const y = (v: number) => 5 + (1 - v / 100) * (BOTTOM - 8);
  const leave = useReading(ref, () => setHovered(null));
  const read = (e: PointerEvent<SVGSVGElement>) => {
    const position = (pointerX(e) - 2) / (width - 8);
    setHovered(Math.max(0, Math.min(last, Math.round(position * last))));
  };

  return (
    <div ref={ref} className="trend">
      {width > 0 && (
        <svg
          width={width} height={HEIGHT} role="img"
          aria-label={`Last ${values.length} trading days: from ${values[0]} to ${values[last]}, highest ${Math.max(...values)}`}
          onPointerDown={read}
          onPointerMove={read}
          onPointerLeave={leave}
        >
          <line x1={0} x2={width} y1={y(0)} y2={y(0)} stroke="var(--grid)" />
          <polyline points={values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ")} fill="none" stroke="var(--mark)" strokeWidth={1.6} strokeLinejoin="round" />
          {hovered !== null && <circle cx={x(hovered)} cy={y(values[hovered])} r={3.5} fill="var(--mark)" />}
          <circle cx={x(last)} cy={y(values[last])} r={4} fill={color} stroke="var(--card)" strokeWidth={2} />
          <text x={0} y={HEIGHT - 3}>{hovered === null ? `Last ${values.length} trading days` : `${formatDate(dates[hovered])}: ${values[hovered]}`}</text>
          <text x={width} y={HEIGHT - 3} textAnchor="end">Today</text>
        </svg>
      )}
    </div>
  );
}
