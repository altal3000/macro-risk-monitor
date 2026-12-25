"""Rebuild past scores by replaying history: each day is scored only with data published by then."""
import argparse
import logging
from functools import partial
from multiprocessing import Pool

import pandas as pd

import feature_eng as fe
import train_score as ts

logger = logging.getLogger(__name__)

MIN_HISTORY = 90  # trading days needed before the first score


# --- Rebuild the data as it looked on a given day ---
def as_of(df: pd.DataFrame, gpr: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    seen  = df.loc[:day].copy()
    month = day.replace(day=1)

    # AI-GPR: published monthly, a few days into the next month
    gpr_end = (month if day.day >= 5 else month - pd.DateOffset(months=1)) - pd.Timedelta(days=1)
    for col in ts.GEO_BLOCK:
        seen[col] = fe.extend_past_publication(gpr[col].loc[:gpr_end], day).reindex(seen.index)
    seen["gpr_is_stale"] = (day - gpr_end).days > 10

    # CPI: published around the middle of the next month
    cpi_month = month - pd.DateOffset(months=1 if day.day >= 15 else 2)
    hold_last(seen, "cpi_yoy", seen.index >= cpi_month + pd.DateOffset(months=1))

    # Dollar index: published weekly. Credit spread and fed rate: a day later
    hold_last(seen, "dxy_zscore", seen.index > day - pd.Timedelta(days=day.dayofweek + 3))
    for col in ["hy_spread", "hy_spread_chg_5d", "fed_rate"]:
        hold_last(seen, col, seen.index == day)
    return seen


def hold_last(df: pd.DataFrame, col: str, unpublished) -> None:
    if unpublished.any() and not unpublished.all():
        df.loc[unpublished, col] = df.loc[~unpublished, col].iloc[-1]


def score_as_of(day: pd.Timestamp, df: pd.DataFrame, gpr: pd.DataFrame) -> dict:
    logging.disable(logging.INFO)
    seen = as_of(df, gpr, day)
    result = ts.score_last_day(seen, n_jobs=1)
    result["gpr_is_stale"] = bool(seen["gpr_is_stale"].iloc[-1])
    return result


# --- Store replayed days, keeping all other rows ---
def store(con, results: list) -> None:
    results = sorted(results, key=lambda r: r["date"])
    start   = results[0]["date"]
    scores  = pd.Series({r["date"]: r["risk_score"] for r in results})
    flags, thresholds = ts.compute_anomaly_flags(ts.with_past_scores(con, scores))

    con.execute("DELETE FROM risk_scores WHERE date BETWEEN ? AND ?", [start.date(), results[-1]["date"].date()])
    for r in results:
        ts.write_record(con, r, flags.loc[r["date"]], thresholds.loc[r["date"]],
                        quality_flags="", gpr_is_stale=r["gpr_is_stale"], model_version=f"replay-{ts.TODAY}")


# --- Days to replay ---
def select_days(index: pd.DatetimeIndex, start: str = None, recent: int = None) -> pd.DatetimeIndex:
    days = index[MIN_HISTORY:]
    if recent:
        return days[-recent - 1:-1]  # the last day itself is scored by train_score.py
    return days[days >= start] if start else days


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", help="First day to replay (default: all history, which is slow)")
    parser.add_argument("--recent", type=int, help="Replay only the N days before the last one, to pick up corrected prices")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    df      = ts.load_features().dropna(subset=ts.ALL_FEATURES)
    gpr, *_ = fe.compute_geo_features(raw := fe.read_from_s3("gpr"), raw.index.max())
    days    = select_days(df.index, args.start, args.recent)
    logger.info(f"Replaying {len(days)} days")

    job = partial(score_as_of, df=df, gpr=gpr)
    if args.workers > 1:
        with Pool(args.workers) as pool:
            results = pool.map(job, days, chunksize=8)
    else:
        results = [job(day) for day in days]
    logging.disable(logging.NOTSET)

    con = ts.open_scores_db()
    if not (args.start or args.recent):
        con.execute("DELETE FROM risk_scores")
    store(con, results)
    con.close()
    ts.s3.upload_file(ts.DB_PATH, ts.S3_BUCKET, "macro_risk_monitor.duckdb")
    logger.info(f"Replay complete — {len(results)} days written")
