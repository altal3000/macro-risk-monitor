"""Runs feature engineering, validation, scoring and the dashboard on synthetic data."""
import runpy
import shutil
import sys
from datetime import datetime
from pathlib import Path

import boto3
import duckdb
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import backfill as bf
import feature_eng as fe
import train_score as ts

SRC = Path(__file__).parent.parent / "src"
REPLAY_START = str((pd.Timestamp(ts.LAST_TRADING_DAY) - pd.Timedelta(days=20)).date())


class LocalS3:
    """Stands in for the S3 client, backed by a folder."""

    def __init__(self, root):
        self.root = root

    def download_file(self, bucket, key, path):
        shutil.copy(self.root / key, path)

    def upload_file(self, path, bucket, key):
        target = self.root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, target)


def write_raw_data(root):
    rng = np.random.default_rng(0)
    end = pd.Timestamp(ts.LAST_TRADING_DAY)
    days = pd.date_range(end - pd.Timedelta(days=1300), end)
    today = datetime.today().strftime("%Y-%m-%d")

    def walk(index, start, step):
        return pd.Series(start + rng.normal(0, step, len(index)).cumsum() * 0.1, index=index)

    bdays = days[days.dayofweek < 5]
    tickers = ["BZ=F", "CL=F", "NG=F", "XLE", "XOP", "^OVX", "^VIX"]
    prices = pd.DataFrame({t: walk(bdays, 60, 1) for t in tickers})
    fred = pd.DataFrame({c: walk(days, 5, 0.1) for c in ["fed_rate", "yield_curve", "dxy", "hy_spread", "brent"]})
    fred["cpi"] = pd.Series(300.0 + np.arange(len(days)) * 0.02, index=days)[days.day == 1]

    gpr_days = days[:-25]
    gpr = pd.DataFrame({"GPR_AI": rng.normal(100, 30, len(gpr_days)),
                        "GPR_OIL": rng.normal(100, 30, len(gpr_days)),
                        "gpr_days_stale": 25, "gpr_is_stale": True}, index=gpr_days)

    for name, df in {"yfinance": prices, "fred": fred, "gpr": gpr}.items():
        path = root / "raw" / name / f"{today}.parquet"
        path.parent.mkdir(parents=True)
        df.to_parquet(path)


def write_past_scores(root):
    """Two years of earlier scores, so thresholds and the dashboard have a history."""
    rng = np.random.default_rng(0)
    days = pd.bdate_range(end=pd.Timestamp(REPLAY_START) - pd.Timedelta(days=1), periods=500)
    con = ts.setup_duckdb()
    bf.store(con, [{"date": d, "risk_score": rng.random(), "scores_if": 0.0, "scores_z": 0.0, "scores_cp": 0.0,
                    "top_drivers": pd.Series({"fed_rate": 1.0}), "gpr_is_stale": False} for d in days])
    con.close()
    shutil.copy(ts.DB_PATH, root / "macro_risk_monitor.duckdb")


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    root = tmp_path_factory.mktemp("s3")
    work = tmp_path_factory.mktemp("work")
    write_raw_data(root)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(boto3, "client", lambda *a, **k: LocalS3(root))
        mp.setattr(ts, "s3", LocalS3(root))  # backfill reuses these already imported modules
        mp.setattr(fe, "s3", LocalS3(root))
        mp.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{work}/mlflow.db")
        mp.chdir(work)
        write_past_scores(root)
        for script, args in [("feature_eng", []), ("validate", []), ("backfill", ["--start", REPLAY_START, "--workers", "1"]),
                             ("backfill", ["--recent", "3", "--workers", "1"]), ("train_score", [])]:
            mp.setattr(sys, "argv", [script, *args])
            runpy.run_path(str(SRC / f"{script}.py"), run_name="__main__")
        yield root


def test_recent_features_are_complete_and_not_frozen(store):
    f = pd.read_parquet(store / "features/features_window.parquet").iloc[-30:]
    assert f[ts.ALL_FEATURES].notna().all().all()
    for col in ["brent_vol_20d", "ovx_zscore", "vix_zscore", "geo_signal"]:
        assert f[col].nunique() > 10, f"{col} looks frozen"


def test_scores_are_written_for_trading_days_only(store):
    con = duckdb.connect(str(store / "macro_risk_monitor.duckdb"), read_only=True)
    df = con.execute("SELECT * FROM risk_scores ORDER BY date").fetchdf()
    con.close()
    assert df["date"].max() == pd.Timestamp(ts.LAST_TRADING_DAY)
    assert len(df) > 505
    assert df["threshold_1y"].iloc[-1] > 0
    assert (df["date"].dt.dayofweek < 5).all()
    assert df["risk_score"].notna().all()
    assert df["date"].is_unique


def test_dashboard_renders(store):
    app = AppTest.from_file(str(SRC / "dashboard.py"), default_timeout=60).run()
    assert not app.exception
    expected = pd.Timestamp(ts.LAST_TRADING_DAY).strftime("%B %d, %Y")
    assert any(expected in m.value for m in app.markdown)
