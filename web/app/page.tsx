import Areas from "@/components/Areas";
import Drivers from "@/components/Drivers";
import RiskIndex from "@/components/RiskIndex";
import { history, today, YEAR, yearAreas } from "@/lib/data";

export default function Overview() {
  return (
    <>
      <div className="top">
        <RiskIndex index={today.index} score={today.score} scores={history.score} signalCount={Object.values(today.signals).flat().length} dates={history.dates.slice(-today.index.year.recent.length)} />
        <Drivers drivers={today.drivers} />
      </div>
      <Areas areas={today.areas} details={today.details} year={yearAreas} dates={history.dates.slice(-YEAR)} />
    </>
  );
}
