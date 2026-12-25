import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pytest

import train_score as ts


@pytest.fixture
def shifted_features():
    """Noise with a clear regime shift in every feature halfway through."""
    idx = pd.bdate_range("2022-01-03", periods=600)
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(0, 0.1, (600, len(ts.ALL_FEATURES))), index=idx, columns=ts.ALL_FEATURES)
    df.iloc[300:] += 5
    return df


def test_regime_shift_reaches_trading_days_and_fades(shifted_features):
    cp = ts.compute_changepoint_signal(shifted_features)
    peak = cp.argmax()
    assert cp.index.equals(shifted_features.index)
    assert abs(peak - 300) <= 5
    assert cp.iloc[peak] == pytest.approx(1.0)
    assert cp.iloc[peak + ts.CHANGEPOINT_HALFLIFE] == pytest.approx(0.5)


def test_common_scale():
    out = ts.to_common_scale(pd.Series([10.0, 20.0, 40.0]))
    assert out.min() == 0
    assert out.std() == pytest.approx(1)
    assert (ts.to_common_scale(pd.Series([3.0, 3.0])) == 0).all()


def test_ensemble_ignores_raw_signal_size():
    rng = np.random.default_rng(1)
    a, b, c = (pd.Series(rng.random(500)) for _ in range(3))
    pd.testing.assert_series_equal(ts.ensemble(a, b, c), ts.ensemble(a * 100, b, c / 50))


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
