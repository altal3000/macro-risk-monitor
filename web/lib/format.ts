import type { Level } from "./data";

export const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export const monthName = (date: string) => MONTHS[Number(date.slice(5, 7)) - 1];
export const formatDate = (date: string) => `${Number(date.slice(8))} ${monthName(date)} ${date.slice(0, 4)}`;

// A signal's place against its last 60 trading days, in units of its normal swing
export function position({ direction, distance }: { direction: "above" | "below"; distance: number }): string {
  if (distance < 0.5) return "Close to its 3-month average";
  return direction === "above" ? "↑ Above its 3-month average" : "↓ Below its 3-month average";
}

export const LEVELS: Record<Level, { name: string; color: string }> = {
  calm: { name: "Calm", color: "var(--calm)" },
  normal: { name: "Normal", color: "var(--foreground)" },
  elevated: { name: "Elevated", color: "var(--elevated)" },
  high: { name: "High", color: "var(--high)" },
};

export function areaLevel(value: number | null): Level | null {
  if (value === null) return null;
  if (value > 95) return "high";
  if (value >= 90) return "elevated";
  return value >= 40 ? "normal" : "calm";
}

export const areaColor = (value: number | null) => `var(--area-${areaLevel(value) ?? "none"})`;

// The same 0 to 100 number as on the overview: the share of the day's past year with a lower score
export function rankInPastYear(score: number[], day: number): number {
  const year = score.slice(Math.max(0, day - 251), day + 1);
  return Math.round((year.filter((v) => v < score[day]).length / year.length) * 100);
}
