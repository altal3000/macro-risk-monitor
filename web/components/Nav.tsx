"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const TABS = [
  ["/", "Overview"],
  ["/history", "History"],
  ["/anomalies", "Anomaly log"],
  ["/methodology", "Methodology"],
];

export default function Nav() {
  const path = usePathname();
  return (
    <nav className="tabs">
      {TABS.map(([href, name]) => (
        <Link key={href} href={href} aria-current={path === href ? "page" : undefined}>{name}</Link>
      ))}
    </nav>
  );
}
