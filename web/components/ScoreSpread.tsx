const WIDTH = 600;
const HEIGHT = 72;
const BARS = 36;

// How many days had each score. Bars start and end exactly at today's score, so the highlighted ones are the days below it
export default function ScoreSpread({ scores, today, color }: { scores: number[]; today: number; color: string }) {
  const low = Math.min(...scores), high = Math.max(...scores);
  const step = (high - low) / BARS || 1;
  const first = Math.floor((low - today) / step), last = Math.floor((high - today) / step);
  const counts = Array.from({ length: last - first + 1 }, () => 0);
  for (const s of scores) counts[Math.floor((s - today) / step) - first] += 1;

  const bar = WIDTH / counts.length, tallest = Math.max(...counts);
  const line = -first * bar;
  const nearEnd = line > WIDTH * 0.7;
  const share = (line / WIDTH) * 100;
  // Labels are plain text, so they keep their size on a phone
  return (
    <div className="spread" role="img" aria-label={`Scores from ${low.toFixed(1)} to ${high.toFixed(1)}, today ${today.toFixed(2)}`}>
      <b style={nearEnd ? { right: `${100 - share}%` } : { left: `${share}%` }}>Today {today.toFixed(2)}</b>
      <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} preserveAspectRatio="none">
        {counts.map((count, i) => {
          const height = (count / tallest) * (HEIGHT - 8);
          return <rect key={i} x={i * bar + 1} width={bar - 2} y={HEIGHT - height} height={height} fill={i < -first ? color : "var(--area-normal)"} />;
        })}
        <line x1={line} x2={line} y1={0} y2={HEIGHT} stroke="var(--foreground)" strokeWidth={2} vectorEffect="non-scaling-stroke" />
      </svg>
      <div><span>Lowest score</span><span>Highest score</span></div>
    </div>
  );
}
