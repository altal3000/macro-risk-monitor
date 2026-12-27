export type Tip = { x: number; index: number };

export default function Tooltip({ x, width, title, rows }: { x: number; width: number; title: string; rows: [string, string][] }) {
  // Opens towards the side with more room
  const room = Math.max(0, width - 180); // on a small phone it stays inside the card
  const side = x > width / 2 ? { right: Math.min(width - x + 12, room) } : { left: Math.min(x + 12, room) };
  return (
    <div className="tip" style={side}>
      <b>{title}</b>
      {rows.map(([name, value]) => <div key={name}><span>{name}</span><b>{value}</b></div>)}
    </div>
  );
}
