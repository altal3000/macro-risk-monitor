"use client";

import { useState } from "react";
import type { Today } from "@/lib/data";
import { position } from "@/lib/format";
import Panel from "./Panel";

const SHOWN = 5;
type Driver = Today["drivers"][number];

function List({ drivers, longest, short }: { drivers: Driver[]; longest: number; short?: boolean }) {
  return (
    <ul className="drivers">
      {drivers.map((d) => (
        <li key={d.name}>
          <span>{d.name}<small>{short ? position(d).replace("its 3-month ", "") : position(d)}</small></span>
          <div><i style={{ width: `${(d.share / longest) * 100}%` }} /></div>
          <b>{d.share}%</b>
        </li>
      ))}
    </ul>
  );
}

export default function Drivers({ drivers }: { drivers: Driver[] }) {
  const [open, setOpen] = useState(false);
  const pushing = drivers.filter((d) => d.share > 0);
  const rest = drivers.filter((d) => d.share === 0);
  const top = pushing.slice(0, SHOWN);
  return (
    <section className="card">
      <div className="bar">
        <h2>What shapes the risk today</h2>
        {drivers.length > SHOWN && <button className="link" onClick={() => setOpen(true)} aria-haspopup="dialog">Show all {drivers.length}</button>}
      </div>
      <List drivers={top} longest={top[0].share} short />
      {open && (
        <Panel title="What shapes the risk today" onClose={() => setOpen(false)}>
          <p className="note">Share of what each signal adds to the score</p>
          <List drivers={pushing} longest={top[0].share} />
          {rest.length > 0 && <p className="note"><b>Adding nothing, or less than 1%:</b> {rest.map((d) => d.name).join(", ")}.</p>}
        </Panel>
      )}
    </section>
  );
}
