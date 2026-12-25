import os
import logging
from datetime import datetime

import boto3
import pandas as pd
import numpy as np
import duckdb
import mlflow
import mlflow.sklearn
import shap
from sklearn.ensemble import IsolationForest
import ruptures as rpt
from ruptures.costs import CostRbf
import exchange_calendars as xcals
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

S3_BUCKET = "macro-risk-monitor"
s3 = boto3.client("s3")
TODAY = datetime.today().strftime("%Y-%m-%d")
DB_PATH = "macro_risk_monitor.duckdb"

def get_last_trading_day() -> str:
    cal = xcals.get_calendar("XNYS")
    check = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    while not cal.is_session(check):
        check -= pd.Timedelta(days=1)
    return check.strftime("%Y-%m-%d")

LAST_TRADING_DAY = get_last_trading_day()

PRICE_BLOCK  = ["brent_ret_1d","brent_ret_5d","wti_ret_1d","brent_wti_spread",
                "brent_vol_20d","ng_ret_1d","xle_ret_1d","xle_brent_ratio",
                "ovx_zscore","vix_zscore"]
MACRO_BLOCK  = ["yield_curve","yield_curve_chg_20d","dxy_zscore","hy_spread",
                "hy_spread_chg_5d","fed_rate","cpi_yoy"]
GEO_BLOCK    = ["geo_signal","gpr_oil_zscore"]
ALL_FEATURES = PRICE_BLOCK + MACRO_BLOCK + GEO_BLOCK

ROLLING_WINDOWS = {
    "5y":  1260,
    "1y":  252,
    "qtr": 63
}
ROLLING_PERCENTILE = 0.95
CHANGEPOINT_HALFLIFE = 20  # trading days for a regime shift to lose half its weight

# --- Load features ---
def load_features() -> pd.DataFrame:
    s3.download_file(S3_BUCKET, "features/features_window.parquet", "/tmp/features_window.parquet")
    df = pd.read_parquet("/tmp/features_window.parquet")
    df.index = pd.to_datetime(df.index)
    df = df.ffill()

    # Completed NYSE sessions only — weekends and holidays are just repeated values
    cal = xcals.get_calendar("XNYS", start="2007-01-01")
    df = df[df.index.isin(cal.sessions_in_range(cal.first_session, LAST_TRADING_DAY))]
    logger.info(f"Loaded features: {df.shape}")
    return df

# --- Reduce features ---
def reduce_features(df: pd.DataFrame, threshold: float = 0.85) -> list:
    corr = df[ALL_FEATURES].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    reduced = [f for f in ALL_FEATURES if f not in to_drop]
    logger.info(f"Reduced features: {len(ALL_FEATURES)} → {len(reduced)} (dropped: {to_drop})")
    return reduced

# --- Isolation Forest ---
def fit_isolation_forest(df: pd.DataFrame, features: list, n_jobs: int = -1) -> tuple:
    weights = df["data_quality_score"].values
    X = df[features].values

    iso = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42,
        n_jobs=n_jobs
    )
    iso.fit(X, sample_weight=weights)

    scores = -iso.decision_function(X)
    scores_norm = (scores - scores.mean()) / scores.std()
    scores_norm = scores_norm - scores_norm.min()

    logger.info(f"IsolationForest fitted on {len(features)} features, "
                f"mean={scores_norm.mean():.3f}, std={scores_norm.std():.3f}")
    return iso, pd.Series(scores_norm, index=df.index)

# --- Z-score ---
def compute_zscore_signal(df: pd.DataFrame, window: int = 60) -> pd.Series:

    def rolling_zscore(series):
        mu = series.rolling(window).mean()
        sigma = series.rolling(window).std().clip(lower=1e-6)
        return (series - mu) / sigma

    zscores = df[ALL_FEATURES].apply(rolling_zscore)

    scores_price = zscores[PRICE_BLOCK].abs().max(axis=1)
    scores_macro = zscores[MACRO_BLOCK].abs().max(axis=1)
    scores_geo   = zscores[GEO_BLOCK].abs().max(axis=1)

    combined = (scores_price + scores_macro + scores_geo) / 3
    scores_norm = combined.clip(upper=5) / 5

    logger.info("Z-score signal computed")
    return scores_norm

# --- Change point ---
class FastRbf(CostRbf):
    """Same cost as ruptures' rbf, with constant-time lookups via a summed-area table."""
    def fit(self, signal):
        super().fit(signal)
        gram = self.gram
        self.area = np.zeros((len(gram) + 1, len(gram) + 1))
        self.area[1:, 1:] = gram.cumsum(axis=0).cumsum(axis=1)
        self.diag = np.r_[0, np.diagonal(gram).cumsum()]
        return self

    def error(self, start, end):
        if end - start < self.min_size:
            raise rpt.exceptions.NotEnoughPoints
        a = self.area
        total = a[end, end] - a[start, end] - a[end, start] + a[start, start]
        return self.diag[end] - self.diag[start] - total / (end - start)

# Share of features with a regime shift, fading over the following weeks
def compute_changepoint_signal(df: pd.DataFrame, penalty: int = 10) -> pd.Series:
    scores = pd.Series(0.0, index=df.index)
    weekly = df[ALL_FEATURES].resample("W").last().dropna()

    for col in ALL_FEATURES:
        series = weekly[col].values
        try:
            algo = rpt.Pelt(custom_cost=FastRbf()).fit(series)
            breakpoints = algo.predict(pen=penalty)
            for bp in breakpoints[:-1]:
                if bp < len(weekly):
                    # Weeks are labelled by Sunday — use the last trading day of that week
                    pos = df.index.searchsorted(weekly.index[bp], side="right") - 1
                    scores.iloc[pos] += 1
        except Exception:
            continue

    decay = 0.5 ** (1 / CHANGEPOINT_HALFLIFE)
    scores = scores.ewm(alpha=1 - decay, adjust=False).mean() / (1 - decay)
    scores_norm = scores / len(ALL_FEATURES)
    logger.info("Change point signal computed")
    return scores_norm

# --- Common scale ---
# Unit variance, starting at zero — so ensemble weights reflect real influence
def to_common_scale(scores: pd.Series) -> pd.Series:
    std = scores.std()
    if not std > 0:
        return scores * 0.0
    return (scores - scores.min()) / std

# --- Ensemble ---
def ensemble(
    scores_if: pd.Series,
    scores_z: pd.Series,
    scores_cp: pd.Series,
    w_if: float = 0.4,
    w_z: float = 0.35,
    w_cp: float = 0.25
) -> pd.Series:

    idx = scores_if.index
    scores_if = to_common_scale(scores_if)
    scores_z  = to_common_scale(scores_z.reindex(idx)).fillna(0)
    scores_cp = to_common_scale(scores_cp.reindex(idx)).fillna(0)

    risk_score = w_if * scores_if + w_z * scores_z + w_cp * scores_cp
    logger.info(f"Ensemble: mean={risk_score.mean():.3f}")
    return risk_score

# --- Compute anomaly flags and thresholds ---
# Expects scores as they were given on each day, so every day is compared with its own past only
def compute_anomaly_flags(risk_score: pd.Series) -> tuple:
    thresholds = pd.DataFrame(index=risk_score.index)
    thresholds["threshold_static"] = risk_score.expanding(ROLLING_WINDOWS["1y"]).quantile(ROLLING_PERCENTILE)
    for name, window in ROLLING_WINDOWS.items():
        thresholds[f"threshold_{name}"] = risk_score.rolling(window, min_periods=window//2).quantile(ROLLING_PERCENTILE)

    flags = pd.DataFrame({
        col.replace("threshold_", "anomaly_"): risk_score > thresholds[col] for col in thresholds
    })
    return flags, thresholds

# --- SHAP + z-score attribution for the last day ---
def compute_drivers(iso: IsolationForest, df: pd.DataFrame, features: list) -> pd.Series:
    shap_values = np.abs(shap.TreeExplainer(iso).shap_values(df[features].iloc[[-1]].values))[0]
    shap_norm = pd.Series(shap_values / shap_values.sum(), index=features) * 0.4

    recent = df[features].iloc[-60:]
    z_abs = ((recent.iloc[-1] - recent.mean()) / recent.std().clip(lower=1e-6)).abs()
    z_norm = (z_abs / z_abs.sum()).fillna(0) * 0.35
    return shap_norm + z_norm

# --- Score the last day of df, using nothing after it ---
def score_last_day(df: pd.DataFrame, n_jobs: int = -1) -> dict:
    features       = reduce_features(df)
    iso, scores_if = fit_isolation_forest(df, features, n_jobs)
    scores_z       = compute_zscore_signal(df)
    scores_cp      = compute_changepoint_signal(df)
    risk_score     = ensemble(scores_if, scores_z, scores_cp)
    return {
        "date":        df.index[-1],
        "risk_score":  float(risk_score.iloc[-1]),
        "scores_if":   float(scores_if.iloc[-1]),
        "scores_z":    float(scores_z.iloc[-1]),
        "scores_cp":   float(scores_cp.iloc[-1]),
        "top_drivers": compute_drivers(iso, df, features),
        "features":    features,
    }

# --- DuckDB setup ---
def setup_duckdb() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS risk_scores (
            date                DATE PRIMARY KEY,
            risk_score          FLOAT,
            anomaly_static      BOOLEAN,
            anomaly_5y          BOOLEAN,
            anomaly_1y          BOOLEAN,
            anomaly_qtr         BOOLEAN,
            threshold_static    FLOAT,
            threshold_5y        FLOAT,
            threshold_1y        FLOAT,
            threshold_qtr       FLOAT,
            scores_if           FLOAT,
            scores_z            FLOAT,
            scores_cp           FLOAT,
            top_drivers         VARCHAR,
            top_driver_values   VARCHAR,
            data_quality_flags  VARCHAR,
            gpr_is_stale        BOOLEAN,
            model_version       VARCHAR
        )
    """)
    # Schema migration — add missing columns if schema changed
    existing = [r[0] for r in con.execute("DESCRIBE risk_scores").fetchall()]
    for col, dtype in [
        ("threshold_static", "FLOAT"),
        ("threshold_5y",     "FLOAT"),
        ("threshold_1y",     "FLOAT"),
        ("threshold_qtr",    "FLOAT"),
    ]:
        if col not in existing:
            con.execute(f"ALTER TABLE risk_scores ADD COLUMN {col} {dtype}")
            logger.info(f"Schema migration: added column {col}")
    logger.info("DuckDB ready")
    return con

# --- Put new scores after the stored ones ---
def with_past_scores(con: duckdb.DuckDBPyConnection, scores: pd.Series) -> pd.Series:
    rows = con.execute("SELECT date, risk_score FROM risk_scores WHERE date < ? ORDER BY date",
                       [scores.index[0].date()]).fetchdf()
    if rows.empty:
        return scores
    past = pd.Series(rows["risk_score"].astype(float).values, index=pd.to_datetime(rows["date"]))
    return pd.concat([past, scores])

# --- Write record ---
def write_record(con: duckdb.DuckDBPyConnection, result: dict, flags: pd.Series, thresholds: pd.Series,
                 quality_flags: str, gpr_is_stale: bool, model_version: str) -> None:
    drivers = result["top_drivers"].sort_values(ascending=False).head(5)
    con.execute("""
        INSERT OR REPLACE INTO risk_scores (
            date, risk_score, anomaly_static, anomaly_5y, anomaly_1y, anomaly_qtr,
            threshold_static, threshold_5y, threshold_1y, threshold_qtr,
            scores_if, scores_z, scores_cp, top_drivers, top_driver_values,
            data_quality_flags, gpr_is_stale, model_version
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, [
        result["date"].strftime("%Y-%m-%d"),
        result["risk_score"],
        *[bool(flags[f"anomaly_{w}"]) for w in ("static", "5y", "1y", "qtr")],
        *[float(thresholds[f"threshold_{w}"]) for w in ("static", "5y", "1y", "qtr")],
        result["scores_if"],
        result["scores_z"],
        result["scores_cp"],
        str(drivers.index.tolist()),
        str({k: float(v) for k, v in drivers.items()}),
        quality_flags,
        bool(gpr_is_stale),
        model_version,
    ])

# --- Download stored scores ---
def open_scores_db() -> duckdb.DuckDBPyConnection:
    try:
        s3.download_file(S3_BUCKET, "macro_risk_monitor.duckdb", DB_PATH)
        logger.info("Downloaded existing DuckDB from S3")
    except Exception as e:
        logger.info(f"No existing DuckDB on S3 — starting fresh: {e}")
    return setup_duckdb()

# --- Train and score ---
if __name__ == "__main__":
    logger.info(f"Starting train/score — {TODAY}, scoring for {LAST_TRADING_DAY}")

    df_full  = load_features()
    df_train = df_full.dropna(subset=ALL_FEATURES)
    if df_train.index[-1] != pd.Timestamp(LAST_TRADING_DAY):
        logger.warning(f"LAST_TRADING_DAY {LAST_TRADING_DAY} not in data — using {df_train.index[-1].date()}")

    with mlflow.start_run():
        result = score_last_day(df_train)
        date   = result["date"]

        con    = open_scores_db()
        scores = with_past_scores(con, pd.Series({date: result["risk_score"]}))
        flags, thresholds = compute_anomaly_flags(scores)

        mlflow.log_param("features_if", result["features"])
        mlflow.log_param("contamination", 0.05)
        mlflow.log_param("n_estimators", 200)
        mlflow.log_param("rolling_percentile", ROLLING_PERCENTILE)
        mlflow.log_metric("risk_score", result["risk_score"])
        mlflow.log_metric("anomaly_rate_1y", float(flags["anomaly_1y"].iloc[-252:].mean()))

        write_record(
            con, result, flags.iloc[-1], thresholds.iloc[-1],
            quality_flags=df_full["data_quality_flags"].iloc[-1],
            gpr_is_stale=df_full["gpr_is_stale"].iloc[-1],
            model_version=mlflow.active_run().info.run_id,
        )
        con.close()
        logger.info(f"Written score for {date.date()}: {result['risk_score']:.2f} "
                    f"(compared with {len(scores) - 1} past scores)")

        s3.upload_file(DB_PATH, S3_BUCKET, "macro_risk_monitor.duckdb")
        logger.info("DuckDB uploaded to S3")

    logger.info("Train/score complete")
