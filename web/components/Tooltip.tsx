export type Tip = { x: number; index: number };

export default function Tooltip({ x, width, title, rows }: { x: number; width: number; title: string; rows: [string, string][] }) {
  // Opens towards the side with more room
  const side = x > width / 2 ? { right: width - x + 12 } : { left: x + 12 };
  return (
    <div className="tip" style={side}>
      <b>{title}</b>
      {rows.map(([name, value]) => <div key={name}><span>{name}</span><b>{value}</b></div>)}
    </div>
  );
}
