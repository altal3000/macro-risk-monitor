import AreaStrip from "@/components/AreaStrip";
import HistoryChart from "@/components/HistoryChart";
import { history, QUARTER, recentAreas, today } from "@/lib/data";

export default function HistoryPage() {
  return (
    <>
      <HistoryChart dates={history.dates} score={history.score} line={history.line} ordinary={history.ordinary}
        anomalies={history.anomalies.map((a) => a.date)} level={today.index.year.level} />
      <AreaStrip dates={history.dates.slice(-QUARTER)} areas={recentAreas} />
    </>
  );
}
