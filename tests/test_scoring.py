import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pytest

import train_score as ts


def test_common_scale():
    out = ts.to_common_scale(pd.Series([10.0, 20.0, 40.0]))
    assert out.min() == 0
    assert out.std() == pytest.approx(1)
    assert (ts.to_common_scale(pd.Series([3.0, 3.0])) == 0).all()


def test_ensemble_ignores_raw_signal_size():
    rng = np.random.default_rng(1)
    a, b = (pd.Series(rng.random(500)) for _ in range(2))
    pd.testing.assert_series_equal(ts.ensemble(a, b), ts.ensemble(a * 100, b / 50))


def test_only_completed_trading_days_are_scored(monkeypatch):
    days = pd.date_range("2025-06-01", "2025-07-15")
    monkeypatch.setattr(ts, "LAST_TRADING_DAY", "2025-07-10")
    monkeypatch.setattr(ts.s3, "download_file", lambda *a: None)
    monkeypatch.setattr(ts.pd, "read_parquet", lambda path: pd.DataFrame({"x": 1.0}, index=days))
    out = ts.load_features().index
    assert (out.dayofweek < 5).all()
    assert pd.Timestamp("2025-07-04") not in out
    assert out[-1] == pd.Timestamp("2025-07-10")
    assert len(out) == len(xcals.get_calendar("XNYS").sessions_in_range("2025-06-01", "2025-07-10"))
