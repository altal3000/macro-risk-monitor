"""Test the stored scores against known crises and calm periods. Read-only."""
import logging

import duckdb
import numpy as np
import pandas as pd

import train_score as ts

WINDOW = 10  # trading days looked at after each event
VIEWS  = {"Historical": "anomaly_static", "5-year": "anomaly_5y", "1-year": "anomaly_1y", "Quarter": "anomaly_qtr"}

# First trading day on which markets could react
EVENTS = {
    "2008 Lehman collapse":           "2008-09-15",
    "2010 Flash Crash":               "2010-05-06",
    "2011 Arab Spring (Libya)":       "2011-02-22",
    "2011 US debt downgrade":         "2011-08-05",
    "2019 Abqaiq drone attack":       "2019-09-16",
    "2020 COVID crash":               "2020-02-24",
    "2021 Omicron":                   "2021-11-26",
    "2022 Russia-Ukraine invasion":   "2022-02-24",
    "2023 SVB collapse":              "2023-03-10",
    "2023 Hamas attack":              "2023-10-09",
    "2024 Iran-Israel escalation":    "2024-04-15",
    "2025 Tariff shock":              "2025-04-03",
    "2026 US-Israel strikes on Iran": "2026-03-02",
}


# --- Load data ---
def load_scores() -> pd.DataFrame:
    path = "/tmp/evaluate_scores.duckdb"
    ts.s3.download_file(ts.S3_BUCKET, "macro_risk_monitor.duckdb", path)
    con = duckdb.connect(path, read_only=True)
    df = con.execute("SELECT * FROM risk_scores ORDER BY date").fetchdf()
    con.close()
    return df.set_index(pd.to_datetime(df["date"]))


def load_latest_raw(source: str) -> pd.DataFrame:
    for age in range(10):
        day = (pd.Timestamp.today() - pd.Timedelta(days=age)).strftime("%Y-%m-%d")
        path = f"/tmp/evaluate_{source}.parquet"
        try:
            ts.s3.download_file(ts.S3_BUCKET, f"raw/{source}/{day}.parquet", path)
            return pd.read_parquet(path)
        except Exception:
            continue
    raise RuntimeError(f"No recent raw data for {source}")


def load_oil() -> pd.DataFrame:
    prices = load_latest_raw("yfinance").loc["2007":]
    prices = prices[prices.index.dayofweek < 5].ffill(limit=5)
    brent  = load_latest_raw("fred")["brent"].reindex(prices.index).ffill()
    oil = pd.DataFrame({"brent": prices["BZ=F"].combine_first(brent), "wti": prices["CL=F"]})
    return np.log(oil.clip(lower=1))


# --- How much oil really moved: largest move from the close before the event ---
def oil_impact(oil: pd.DataFrame) -> pd.DataFrame:
    before = oil.shift(1)
    move = pd.concat([(oil.shift(-k) - before).abs() for k in range(WINDOW)]).groupby(level=0).max()
    rank = move.rank(pct=True).mean(axis=1)
    impact = pd.cut(rank, [0, 0.75, 0.90, 1], labels=["Minor", "Medium", "Major"], right=False, include_lowest=True)
    return pd.DataFrame({"brent_move": np.exp(move["brent"]) - 1, "impact": impact})


# --- Periods well away from every event ---
def calm_periods(index: pd.DatetimeIndex) -> list:
    near = np.zeros(len(index), bool)
    for day in EVENTS.values():
        pos = index.searchsorted(pd.Timestamp(day))
        near[max(0, pos - 20):pos + 63] = True
    first = ts.ROLLING_WINDOWS["1y"]
    return [slice(i, i + WINDOW) for i in range(first, len(index) - WINDOW, WINDOW) if not near[i:i + WINDOW].any()]


def event_periods(index: pd.DatetimeIndex) -> dict:
    starts = {name: index.searchsorted(pd.Timestamp(day)) for name, day in EVENTS.items()}
    return {name: slice(i, i + WINDOW) for name, i in starts.items()}


# --- First flagged trading day of each event ---
def event_table(scores: pd.DataFrame, impact: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for name, period in event_periods(scores.index).items():
        day = impact.index[impact.index.searchsorted(pd.Timestamp(EVENTS[name]))]
        rows[name] = {"Impact on oil": impact.loc[day, "impact"], "Brent move": f"{impact.loc[day, 'brent_move']:.0%}"}
        for view, col in VIEWS.items():
            flags = scores[col].iloc[period].to_numpy(bool)
            rows[name][view] = f"day {flags.argmax() + 1}" if flags.any() else "—"
    return pd.DataFrame(rows).T


# --- Crises caught when two signals are allowed the same share of false alarms ---
def caught_at_equal_false_alarms(signal: pd.Series, events: list, calm: list, share: float) -> int:
    cutoff = np.nanquantile([signal.iloc[p].max() for p in calm], 1 - share)
    return sum(signal.iloc[p].max() > cutoff for p in events)


if __name__ == "__main__":
    logging.disable(logging.INFO)
    scores, oil = load_scores(), load_oil()
    table  = event_table(scores, oil_impact(oil))
    calm   = calm_periods(scores.index)
    events = event_periods(scores.index)

    order = table["Impact on oil"].map({"Major": 0, "Medium": 1, "Minor": 2})
    print(f"First flag within {WINDOW} trading days\n")
    print(table.loc[order.sort_values(kind="stable").index].to_string())

    print(f"\nCalm {WINDOW}-day periods with a flag ({len(calm)} periods)")
    for view, col in VIEWS.items():
        print(f"  {view:<11} {np.mean([scores[col].iloc[p].any() for p in calm]):.0%}"
              f"   (all days: {scores[col].iloc[ts.ROLLING_WINDOWS['1y']:].mean():.1%})")

    def rank_1y(s):
        return s.rolling(ts.ROLLING_WINDOWS["1y"], min_periods=126).rank(pct=True)

    simple  = oil["wti"].diff(5).abs().reindex(scores.index).ffill()
    signals = {"Risk score": rank_1y(scores["risk_score"]), "Weekly WTI move": rank_1y(simple)}
    major   = [events[n] for n in table.index[table["Impact on oil"] == "Major"]]
    other   = [events[n] for n in table.index[table["Impact on oil"] != "Major"]]
    print("\nCrises caught at the same false alarm rate (major, other)")
    for share in (0.05, 0.10, 0.20, 0.30):
        print(f"  {share:.0%}  " + "   ".join(
            f"{name}: {caught_at_equal_false_alarms(s, major, calm, share)}/{len(major)}, "
            f"{caught_at_equal_false_alarms(s, other, calm, share)}/{len(other)}" for name, s in signals.items()))
