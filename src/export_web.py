"""Write the JSON files the website reads. Read-only on S3."""
import argparse
import ast
import json
import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import backfill as bf
import train_score as ts
from evaluate import load_latest_raw

logger = logging.getLogger(__name__)

OUT_DIR = Path(__file__).resolve().parent.parent / "web" / "data"

AREAS = {
    "Oil":           ["brent_ret_1d", "brent_ret_5d", "wti_ret_1d", "brent_wti_spread", "brent_vol_20d"],
    "Gas":           ["ng_ret_1d"],
    "Energy stocks": ["xle_ret_1d", "xle_brent_ratio"],
    "Volatility":    ["vix_zscore", "ovx_zscore"],
    "Economy":       ts.MACRO_BLOCK,
}

# Neutral names: a driver is unusual, which does not say in which direction
SIGNAL_NAMES = {
    "brent_ret_1d":        "Brent daily move",
    "brent_ret_5d":        "Brent weekly move",
    "wti_ret_1d":          "WTI daily move",
    "brent_wti_spread":    "Brent-WTI price gap",
    "brent_vol_20d":       "Oil price swings",
    "ng_ret_1d":           "Natural gas daily move",
    "xle_ret_1d":          "Energy stocks daily move",
    "xle_brent_ratio":     "Energy stocks compared with oil",
    "ovx_zscore":          "Oil volatility index (OVX)",
    "vix_zscore":          "Volatility index (VIX)",
    "yield_curve":         "Yield curve",
    "yield_curve_chg_20d": "Yield curve monthly change",
    "dxy_zscore":          "US dollar",
    "hy_spread":           "Credit spread",
    "hy_spread_chg_5d":    "Credit spread weekly change",
    "fed_rate_chg_5d":     "Interest rates",
    "cpi_yoy":             "Inflation",
}

# How each signal's value is written
SIGNAL_FORMATS = {
    "brent_ret_1d": "{:+.1%}", "brent_ret_5d": "{:+.1%}", "wti_ret_1d": "{:+.1%}", "ng_ret_1d": "{:+.1%}", "xle_ret_1d": "{:+.1%}",
    "brent_wti_spread": "${:.1f}", "brent_vol_20d": "{:.1%} a day", "xle_brent_ratio": "{:.2f}",
    "ovx_zscore": "{:.1f}", "vix_zscore": "{:.1f}", "dxy_zscore": "{:.1f}",
    "yield_curve": "{:.2f}%", "yield_curve_chg_20d": "{:+.2f} pts", "hy_spread": "{:.2f}%", "hy_spread_chg_5d": "{:+.2f} pts",
    "fed_rate_chg_5d": "{:.2f}%", "cpi_yoy": "{:.1f}%",
}

DETAIL_DAYS   = 63   # a signal's line in the area details
NORMAL_DAYS   = 60   # a signal's normal range, same as the z-score part of the model
YEAR          = ts.ROLLING_WINDOWS["1y"]
STRESSED      = 95   # an area is stressed above this level
# Rank within the period: below CALM, large market moves were about a third as common as usual,
# from ELEVATED more than twice as common
CALM          = 40
ELEVATED      = 90
RECENT_DAYS   = 30   # length of the small trend line under the risk number

PERIODS = {
    "quarter":    (ts.ROLLING_WINDOWS["qtr"], "anomaly_qtr"),
    "year":       (YEAR, "anomaly_1y"),
    "five_years": (ts.ROLLING_WINDOWS["5y"], "anomaly_5y"),
    "all":        (None, "anomaly_static"),
}


# --- How far each signal is from its own normal, using only data published by each day ---
def signal_distances(df: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for i in range(NORMAL_DAYS + 40, len(df)):
        day    = df.index[i]
        # Enough rows for the normal range plus data held back for up to two months
        seen   = bf.as_of(df.iloc[max(0, i - NORMAL_DAYS - 60):i + 1], day)
        recent = seen[ts.ALL_FEATURES].iloc[-NORMAL_DAYS:]
        rows[day] = (recent.iloc[-1] - recent.mean()) / recent.std().clip(lower=1e-6)
    return pd.DataFrame(rows).T


# --- 0-100: how unusual each area is compared with its own past year ---
def area_levels(distances: pd.DataFrame) -> pd.DataFrame:
    levels = {}
    for area, signals in AREAS.items():
        furthest = distances[signals].abs().max(axis=1)
        levels[area] = furthest.rolling(YEAR, min_periods=YEAR // 2).rank(pct=True) * 100
    return pd.DataFrame(levels)


def risk_level(is_alarm: bool, rank: float) -> str:
    if is_alarm:
        return "high"
    if rank >= ELEVATED:
        return "elevated"
    return "normal" if rank >= CALM else "calm"


# --- Share of days in the period, up to the last one, with a lower score ---
def rank_in_past(scores: pd.Series, days: int = None) -> int:
    period = scores.iloc[-days:] if days else scores
    return round(float((period < scores.iloc[-1]).mean() * 100))


# --- The risk number against each period, now and over the last weeks ---
def risk_index(scores: pd.DataFrame) -> dict:
    score, index = scores["risk_score"], {}
    for name, (days, flag) in PERIODS.items():
        recent = [rank_in_past(score.iloc[:end], days) for end in range(len(score) - RECENT_DAYS + 1, len(score) + 1)]
        index[name] = {
            "value":  recent[-1],
            "level":  risk_level(bool(scores[flag].iloc[-1]), recent[-1]),
            "recent": recent,
        }
    return index


# --- The signals as people know them: real index levels instead of distances, moves in percent ---
def readable_signals(seen: pd.DataFrame, prices: pd.DataFrame, fred: pd.DataFrame) -> pd.DataFrame:
    shown = seen[ts.ALL_FEATURES].astype(float).copy()
    for col in ("brent_ret_1d", "brent_ret_5d", "wti_ret_1d", "ng_ret_1d", "xle_ret_1d"):
        shown[col] = np.expm1(shown[col])
    levels = {"vix_zscore": prices["^VIX"], "ovx_zscore": prices["^OVX"], "dxy_zscore": fred["dxy"],
              "fed_rate_chg_5d": fred["fed_rate"]}
    for col, level in levels.items():
        shown[col] = level.dropna().reindex(shown.index, method="ffill")
    return shown


# Where the last value stands against the signal's last 60 days
def against_average(values: pd.Series) -> dict:
    recent   = values.iloc[-NORMAL_DAYS:]
    distance = (recent.iloc[-1] - recent.mean()) / max(recent.std(), 1e-6)
    return {"direction": "above" if distance > 0 else "below", "distance": round(float(abs(distance)), 1)}


def signal_details(shown: pd.DataFrame) -> dict:
    return {area: [{
        "name":   SIGNAL_NAMES[s],
        "value":  SIGNAL_FORMATS[s].format(shown[s].iloc[-1]),
        **against_average(shown[s]),
        "recent": [float(f"{v:.4g}") for v in shown[s].iloc[-DETAIL_DAYS:]],
    } for s in signals] for area, signals in AREAS.items()}


def top_drivers(row: pd.Series, shown: pd.DataFrame) -> list:
    area_of = {s: a for a, signals in AREAS.items() for s in signals}
    weights = ast.literal_eval(row["top_driver_values"])
    return [{
        "name":      SIGNAL_NAMES[s],
        "area":      area_of[s],
        "share":     round(w * 100),
        **against_average(shown[s]),
    } for s, w in weights.items()]


# --- Days the model flagged against all history, newest first ---
def anomaly_log(scores: pd.DataFrame) -> list:
    rows = []
    for day, row in scores[scores["anomaly_static"]].iloc[::-1].iterrows():
        weights = ast.literal_eval(row["top_driver_values"])
        rows.append({
            "date":    day.strftime("%Y-%m-%d"),
            "score":   round(float(row["risk_score"]), 2),
            "drivers": [[SIGNAL_NAMES[s], round(w * 100)] for s, w in list(weights.items())[:3] if w > 0],
        })
    return rows


# --- Last real observation of each source ---
def freshness(prices: pd.DataFrame, fred: pd.DataFrame) -> list:
    def last(col):
        return col.dropna().index.max().strftime("%Y-%m-%d")
    return [
        {"name": "Market prices",      "schedule": "daily",   "last": last(prices["CL=F"])},
        {"name": "Rates and credit",   "schedule": "daily",   "last": last(fred["hy_spread"])},
        {"name": "US dollar",          "schedule": "weekly",  "last": last(fred["dxy"])},
        {"name": "Inflation",          "schedule": "monthly", "last": last(fred["cpi"])},
    ]


# The middle score of all days up to each day, over the same history as the anomaly line
def ordinary_day(score: pd.Series) -> pd.Series:
    return score.expanding(YEAR).median()


def build(scores: pd.DataFrame, distances: pd.DataFrame, shown: pd.DataFrame, sources: list) -> tuple:
    levels = area_levels(distances).reindex(scores.index)
    row    = scores.iloc[-1]
    day    = scores.index[-1]
    if levels.loc[day].isna().any():
        raise ValueError(f"No area levels for {day.date()}")
    now    = {a: round(v) for a, v in levels.loc[day].items()}

    today = {
        "date":         day.strftime("%Y-%m-%d"),
        "score":        round(float(row["risk_score"]), 2),
        "index":        risk_index(scores),
        "areas":        now,
        "signals":      {a: [SIGNAL_NAMES[x] for x in signals] for a, signals in AREAS.items()},
        "stressed":     [a for a, v in levels.loc[day].items() if v > STRESSED],
        "drivers":      top_drivers(row, shown),
        "details":      signal_details(shown),
        "sources":      sources,
    }

    def column(s, digits):
        return [None if pd.isna(v) else round(float(v), digits) for v in s]
    history = {
        "dates":     [d.strftime("%Y-%m-%d") for d in scores.index],
        "score":     column(scores["risk_score"], 2),
        "line":      column(scores["threshold_static"], 2),
        "ordinary":  column(ordinary_day(scores["risk_score"]), 2),
        "areas":     {a: column(levels[a], 1) for a in levels},
        "anomalies": anomaly_log(scores),
    }
    return today, history


def load_scores() -> pd.DataFrame:
    con = duckdb.connect(ts.DB_PATH, read_only=True)
    df  = con.execute("SELECT * FROM risk_scores ORDER BY date").fetchdf()
    con.close()
    return df.set_index(pd.to_datetime(df["date"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    ts.DB_PATH = "/tmp/export_scores.duckdb"
    ts.s3.download_file(ts.S3_BUCKET, "macro_risk_monitor.duckdb", ts.DB_PATH)

    df      = ts.load_features().dropna(subset=ts.ALL_FEATURES)
    prices, fred = load_latest_raw("yfinance"), load_latest_raw("fred")
    scores  = load_scores()
    shown   = readable_signals(bf.as_of(df, scores.index[-1]), prices, fred)

    today, history = build(scores, signal_distances(df), shown, freshness(prices, fred))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in {"today": today, "history": history}.items():
        (args.out / f"{name}.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    logger.info(f"Exported {len(history['dates'])} days, last {today['date']}: {today['index']['year']['level']}")
