import AnomalyLog from "@/components/AnomalyLog";
import { history } from "@/lib/data";
import { rankInPastYear } from "@/lib/format";

export default function Anomalies() {
  const { dates, score, anomalies } = history;
  const day = new Map(dates.map((d, i) => [d, i]));
  const rows = anomalies.map((a) => ({ ...a, rank: rankInPastYear(score, day.get(a.date)!) }));
  return <AnomalyLog rows={rows} firstDay={dates[0]} lastDay={dates[dates.length - 1]} />;
}
