import os
import logging
from datetime import datetime
import sys

import boto3
import pandas as pd
import numpy as np
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

S3_BUCKET = "macro-risk-monitor"
s3 = boto3.client("s3")
TODAY = datetime.today().strftime("%Y-%m-%d")
MIN_PRICE_ROWS = 120  # 60-day rolling windows plus margin

# --- S3 read helper ---
def read_from_s3(source: str) -> pd.DataFrame:
    key = f"raw/{source}/{TODAY}.parquet"
    local_path = f"/tmp/{source}_{TODAY}.parquet"
    try:
        s3.download_file(S3_BUCKET, key, local_path)
        df = pd.read_parquet(local_path)
        logger.info(f"Loaded {source}: {df.shape}")
        return df
    except Exception as e:
        logger.warning(f"Could not load {source}: {e}")
        return pd.DataFrame()

# --- Compute the price features ---
def compute_price_features(df_yf: pd.DataFrame, df_fred: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df_yf.index)
    # Carry prices over holiday gaps — a single NaN would blank a whole rolling window
    # Floor at $1: WTI closed at -$37 on 2020-04-20, and a near-zero floor turns that into a -1,600% log return
    prices = df_yf.ffill(limit=5).clip(lower=1)

    # Brent: yfinance BZ=F for recent data, FRED DCOILBRENTEU for historical
    brent_yf   = prices["BZ=F"].where(prices["BZ=F"] > 1e-6)
    brent_fred = df_fred["brent"].reindex(df_yf.index).ffill().clip(lower=1e-6)
    brent      = brent_yf.combine_first(brent_fred)

    f["brent_ret_1d"]     = np.log(brent / brent.shift(1))
    f["brent_ret_5d"]     = np.log(brent / brent.shift(5))
    f["wti_ret_1d"]       = np.log(prices["CL=F"] / prices["CL=F"].shift(1))
    f["brent_wti_spread"] = brent - prices["CL=F"]
    f["brent_vol_20d"]    = f["brent_ret_1d"].rolling(20).std()
    f["ng_ret_1d"]        = np.log(prices["NG=F"] / prices["NG=F"].shift(1))
    f["xle_ret_1d"]       = np.log(prices["XLE"] / prices["XLE"].shift(1))
    f["xle_brent_ratio"]  = prices["XLE"] / brent
    f["ovx_zscore"]       = (prices["^OVX"] - prices["^OVX"].rolling(60).mean()) / prices["^OVX"].rolling(60).std()
    f["vix_zscore"]       = (prices["^VIX"] - prices["^VIX"].rolling(60).mean()) / prices["^VIX"].rolling(60).std()

    logger.info(f"Price features: {f.shape}")
    return f

# --- Compute the macro features ---
def compute_macro_features(df_fred: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df_fred.index)

    f["yield_curve"]         = df_fred["yield_curve"]
    f["yield_curve_chg_20d"] = df_fred["yield_curve"].diff(20)
    f["hy_spread"]           = df_fred["hy_spread"]
    f["hy_spread_chg_5d"]    = df_fred["hy_spread"].diff(5)
    f["fed_rate"]            = df_fred["fed_rate"]

    cpi_monthly = df_fred["cpi"].dropna().pct_change(12) * 100
    f["cpi_yoy"] = cpi_monthly.reindex(df_fred.index).ffill()

    dxy = df_fred["dxy"].dropna()
    dxy_z = (dxy - dxy.rolling(60).mean()) / dxy.rolling(60).std()
    f["dxy_zscore"] = dxy_z.reindex(df_fred.index).ffill()

    logger.info(f"Macro features: {f.shape}")
    return f

# --- Fill the publication lag ---
# Fade from the last week's average toward the 1-year average as the data ages.
# Backtested on 2008-2026: beats both a flat last value and an OVX-based proxy.
def extend_past_publication(series: pd.Series, end: pd.Timestamp) -> pd.Series:
    last = series.last_valid_index()
    missing = pd.date_range(last + pd.Timedelta(days=1), end, freq="D")
    if missing.empty:
        return series
    published = series.loc[:last]
    weight = 0.95 ** np.arange(1, len(missing) + 1)
    estimate = weight * published.iloc[-7:].mean() + (1 - weight) * published.iloc[-365:].mean()
    return pd.concat([published, pd.Series(estimate, index=missing)])

# --- Compute geopolitical features ---
def compute_geo_features(df_gpr: pd.DataFrame, end: pd.Timestamp) -> tuple:
    days_stale = int(df_gpr["gpr_days_stale"].iloc[-1])
    is_stale   = bool(df_gpr["gpr_is_stale"].iloc[-1])

    gpr_oil    = df_gpr["GPR_OIL"]
    oil_zscore = (gpr_oil - gpr_oil.rolling(60).mean()) / gpr_oil.rolling(60).std()

    f = pd.DataFrame({
        "geo_signal":     extend_past_publication(df_gpr["GPR_AI"], end),
        "gpr_oil_zscore": extend_past_publication(oil_zscore, end),
    })

    logger.info(f"Geo features: {f.shape}")
    return f, days_stale, is_stale

# --- Align all features ---
def align_features(
    price_f: pd.DataFrame,
    macro_f: pd.DataFrame,
    geo_f: pd.DataFrame,
    days_stale: int,
    is_stale: bool
) -> pd.DataFrame:
    combined = pd.concat([price_f, macro_f, geo_f], axis=1, sort=True)
    combined = combined.sort_index()
    combined = combined.ffill()
    combined = combined[combined.index >= "2007-01-01"]
    combined["is_trading_day"]     = True
    combined["data_quality_score"] = 1.0
    combined["data_quality_flags"] = ""
    combined["gpr_is_stale"]       = is_stale
    combined["gpr_days_stale"]     = days_stale
    logger.info(f"Aligned features: {combined.shape}")
    return combined

# --- Load existing features ---
def load_existing_features() -> pd.DataFrame:
    try:
        s3.download_file(S3_BUCKET, "features/features_window.parquet", "/tmp/features_window.parquet")
        df = pd.read_parquet("/tmp/features_window.parquet")
        logger.info(f"Loaded existing features: {df.shape}")
        return df
    except Exception as e:
        logger.info("No existing features found — starting fresh")
        return pd.DataFrame()

# --- Engineer features ---
if __name__ == "__main__":
    import sys
    logger.info(f"Starting feature engineering — {TODAY}")

    df_yf   = read_from_s3("yfinance")
    df_fred = read_from_s3("fred")
    df_gpr  = read_from_s3("gpr")

    # If FRED or prices failed — preserve existing features and exit cleanly
    if df_fred.empty or len(df_yf) < MIN_PRICE_ROWS:
        logger.warning(f"Source data unavailable (FRED rows: {len(df_fred)}, price rows: {len(df_yf)}) "
                       "— preserving existing features window")
        existing = load_existing_features()
        if not existing.empty:
            existing.to_parquet("/tmp/features_window.parquet")
            s3.upload_file("/tmp/features_window.parquet", S3_BUCKET, "features/features_window.parquet")
            logger.info("Saved existing features unchanged")
        else:
            logger.error("No existing features to fall back to — pipeline cannot continue")
            sys.exit(1)
        sys.exit(0)

    price_f = compute_price_features(df_yf, df_fred)
    macro_f = compute_macro_features(df_fred)
    geo_f, days_stale, is_stale = compute_geo_features(df_gpr, price_f.index.max())

    features = align_features(price_f, macro_f, geo_f, days_stale, is_stale)

    # Merge with existing — recomputed values win, existing fills what sources no longer provide
    existing = load_existing_features()
    if not existing.empty:
        features = features.combine_first(existing)[features.columns]
        logger.info(f"Merged features: {features.shape}")

    features.to_parquet("/tmp/features_window.parquet")
    s3.upload_file("/tmp/features_window.parquet", S3_BUCKET, "features/features_window.parquet")
    logger.info(f"Saved to s3://{S3_BUCKET}/features/features_window.parquet")

    logger.info("Feature engineering complete")