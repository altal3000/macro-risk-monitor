import duckdb
import numpy as np
import pandas as pd
import pytest

import backfill as bf
import train_score as ts


@pytest.fixture
def history():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2023-01-02", periods=500)
    df = pd.DataFrame(rng.normal(size=(500, len(ts.ALL_FEATURES))), index=idx, columns=ts.ALL_FEATURES)
    df["data_quality_score"] = 1.0
    return df


def test_future_data_cannot_change_a_score(history):
    df = history
    day = df.index[300]
    before = bf.score_as_of(day, df)

    df = df.copy()
    df.loc[df.index > day, ts.ALL_FEATURES] += 100
    after = bf.score_as_of(day, df)

    assert before["risk_score"] == after["risk_score"]
    pd.testing.assert_series_equal(before["top_drivers"], after["top_drivers"])


def test_unpublished_data_is_hidden(history):
    df = history
    day = pd.Timestamp("2024-05-10")
    df["cpi_yoy"] = df.index.month.astype(float)
    seen = bf.as_of(df, day)
    assert seen.index[-1] == day
    assert seen["cpi_yoy"].iloc[-1] == 3  # April CPI comes out in mid-May
    assert seen["hy_spread"].iloc[-1] == df["hy_spread"].loc["2024-05-09"]


def test_thresholds_only_look_back():
    rng = np.random.default_rng(0)
    s = pd.Series(rng.random(600), index=pd.bdate_range("2023-01-02", periods=600))
    changed = s.copy()
    changed.iloc[400:] += 10
    a, b = ts.compute_anomaly_flags(s), ts.compute_anomaly_flags(changed)
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x.iloc[:400], y.iloc[:400])


def test_replay_changes_only_its_own_days(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "DB_PATH", str(tmp_path / "x.duckdb"))

    def result(day, score):
        return {"date": pd.Timestamp(day), "risk_score": score, "scores_if": 0.0, "scores_z": 0.0,
                "top_drivers": pd.Series({"fed_rate_chg_5d": 1.0})}

    con = ts.setup_duckdb()
    bf.store(con, [result("2025-01-02", 1.0), result("2025-01-03", 2.0)])
    bf.store(con, [result("2025-01-06", 3.0)])
    bf.store(con, [result("2025-01-03", 5.0)])
    rows = con.execute("SELECT risk_score FROM risk_scores ORDER BY date").fetchall()
    con.close()
    assert rows == [(1.0,), (5.0,), (3.0,)]


def test_recent_days_stop_before_the_last_day():
    idx = pd.bdate_range("2025-01-01", periods=200)
    assert list(bf.select_days(idx, recent=3)) == list(idx[-4:-1])
    assert len(bf.select_days(idx)) == 200 - bf.MIN_HISTORY


def test_corrected_price_changes_only_days_from_then_on(history):
    df = history
    fixed = df.copy()
    fixed.loc[df.index[300], "ng_ret_1d"] = 8.0
    score = lambda data, i: bf.score_as_of(df.index[i], data)["risk_score"]
    assert score(fixed, 299) == score(df, 299)
    assert score(fixed, 300) > score(df, 300)
