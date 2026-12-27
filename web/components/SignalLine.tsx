// A signal over the last 3 months, with its average as the dashed line
export default function SignalLine({ values }: { values: number[] }) {
  const average = values.slice(-60).reduce((sum, v) => sum + v, 0) / Math.min(60, values.length);
  const low = Math.min(...values), span = Math.max(...values) - low || 1;
  const y = (v: number) => (3 + (1 - (v - low) / span) * 30).toFixed(1);
  return (
    <svg viewBox={`0 0 ${values.length - 1} 36`} preserveAspectRatio="none" aria-hidden="true">
      <line x1={0} x2={values.length - 1} y1={y(average)} y2={y(average)} stroke="var(--faint)" strokeDasharray="4 4" vectorEffect="non-scaling-stroke" />
      <polyline points={values.map((v, i) => `${i},${y(v)}`).join(" ")} fill="none" stroke="var(--mark)" strokeWidth={1.5} strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}
