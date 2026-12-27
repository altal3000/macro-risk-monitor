// Written every day by src/export_web.py
import historyJson from "@/data/history.json";
import todayJson from "@/data/today.json";

export type Level = "calm" | "normal" | "elevated" | "high";

export type Period = "quarter" | "year" | "five_years" | "all";

export type Today = {
  date: string;
  score: number;
  index: Record<Period, { value: number; level: Level; recent: number[] }>;
  areas: Record<string, number>;
  signals: Record<string, string[]>;
  details: Record<string, { name: string; value: string; direction: "above" | "below"; distance: number; recent: number[] }[]>;
  stressed: string[];
  drivers: { name: string; area: string; share: number; direction: "above" | "below"; distance: number }[];
  sources: { name: string; schedule: string; last: string }[];
};

export type History = {
  dates: string[];
  score: number[];
  line: (number | null)[];
  ordinary: (number | null)[];
  areas: Record<string, (number | null)[]>;
  anomalies: { date: string; score: number; drivers: [string, number][] }[];
};

export const today = todayJson as Today;
export const history = historyJson as unknown as History;

export const QUARTER = 63; // trading days
const lastDays = (days: number) => Object.fromEntries(
  Object.entries(history.areas).map(([name, levels]) => [name, levels.slice(-days)]),
);
export const YEAR = 252;
export const recentAreas = lastDays(QUARTER);
export const yearAreas = lastDays(YEAR);
