"use client";

import { useState } from "react";
import type { Today } from "@/lib/data";
import { position } from "@/lib/format";
import Panel from "./Panel";

const SHOWN = 5;
type Driver = Today["drivers"][number];

function List({ drivers, longest }: { drivers: Driver[]; longest: number }) {
  return (
    <ul className="drivers">
      {drivers.map((d) => (
        <li key={d.name}>
          <span>{d.name}<small>{position(d)}</small></span>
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
  const remaining = 100 - top.reduce((sum, d) => sum + d.share, 0);
  return (
    <section className="card">
      <h2>What pushes risk up today</h2>
      <p className="note">Share of the upward push from each signal</p>
      <List drivers={top} longest={top[0].share} />
      <div className="more">
        <span>{remaining > 0 && `Other signals make up the remaining ${remaining}%.`}</span>
        {drivers.length > SHOWN && <button onClick={() => setOpen(true)} aria-haspopup="dialog">Show all {drivers.length}</button>}
      </div>
      {open && (
        <Panel title="What pushes risk up today" onClose={() => setOpen(false)}>
          <p className="note">Share of the upward push from each signal</p>
          <List drivers={pushing} longest={top[0].share} />
          {rest.length > 0 && <p className="note"><b>Adding nothing, or less than 1%:</b> {rest.map((d) => d.name).join(", ")}.</p>}
        </Panel>
      )}
    </section>
  );
}
