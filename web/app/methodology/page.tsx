import { today } from "@/lib/data";
import { formatDate, monthName } from "@/lib/format";

export default function Methodology() {
  const count = Object.values(today.signals).flat().length;
  return (
    <>
      <section className="card text">
        <h2>What it shows</h2>
        <p>How unusual today is for energy markets, compared with past days. It is updated after each trading day from {count} signals, listed below.</p>
        <h2>1. The score</h2>
        <p>Each day gets a score made of two parts with about equal weight:</p>
        <ul>
          <li><b>Distance from recent days.</b> How far the most unusual market signal and the most unusual economic signal are from their last 60 trading days, about 3 months.</li>
          <li><b>Unusual mix.</b> How rare the combination of all signals is, compared with all earlier days. This is measured by a machine learning model, an Isolation Forest, retrained on each trading day since 2008.</li>
        </ul>
        <p>The score starts near 0 and has no upper limit. Very low values count as unusual too, not only very high ones.</p>
        <h2>2. The risk number, 0 to 100</h2>
        <p>The share of days in the chosen period with a lower score. On {formatDate(today.date)} the score was {today.score.toFixed(2)}, higher than on {today.index.year.value}% of days in the past year, so the 1-year number is {today.index.year.value}.</p>
        <h2>3. The levels</h2>
        <p>Set by how common large moves in oil, gas, energy stocks, volatility or credit were in the past at each level:</p>
        <ul>
          <li><b>Calm</b>, below 40: about a third as common as on an average day</li>
          <li><b>Normal</b>, 40 to 90: about average</li>
          <li><b>Elevated</b>, from 90: more than twice as common</li>
          <li><b>High</b>, the top 5% of the period: three to six times as common</li>
        </ul>
        <h2>What shapes the risk</h2>
        <p>How much each signal adds to the score. Signals that make the day look more normal are left out.</p>
        <h2>Stress by area</h2>
        <p>The same idea for one area at a time. It takes the area&apos;s most unusual signal and ranks it from 0 to 100 against the area&apos;s own past year.</p>
        <h2>Anomalies</h2>
        <p>Days with a score in the top 5% of all days since 2008 up to that day.</p>
        <h2>Limits</h2>
        <p>The risk number reflects disruption across several markets. A large move in one market alone, such as natural gas, often does not raise it much. It also changes a lot from day to day, so it is best read together with the last 30 days.</p>
      </section>
      <section className="card">
        <h2>Signals</h2>
        <table>
          <tbody>
            {Object.entries(today.signals).map(([area, signals]) => <tr key={area}><td>{area}</td><td>{signals.join(", ")}</td></tr>)}
          </tbody>
        </table>
      </section>
      <section className="card">
        <h2>Data sources</h2>
        <table>
          <thead><tr><th>Source</th><th>Updated</th><th>Latest data</th></tr></thead>
          <tbody>
            {today.sources.map((s) => (
              <tr key={s.name}>
                <td>{s.name}</td>
                <td>{s.schedule}</td>
                <td>{s.schedule === "monthly" ? `${monthName(s.last)} ${s.last.slice(0, 4)}` : formatDate(s.last)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </>
  );
}
