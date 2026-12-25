import numpy as np
import pandas as pd
import pytest

import feature_eng as fe

TICKERS = ["BZ=F", "CL=F", "NG=F", "XLE", "XOP", "^OVX", "^VIX"]


def make_prices(n=200):
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2025-01-01", periods=n)
    return pd.DataFrame(50 * np.exp(rng.normal(0, 0.02, (n, len(TICKERS))).cumsum(axis=0)),
                        index=idx, columns=TICKERS)


def test_holiday_gap_does_not_blank_rolling_features():
    prices = make_prices()
    prices.iloc[170] = np.nan
    fred = pd.DataFrame({"brent": 50.0}, index=prices.index)
    f = fe.compute_price_features(prices, fred)
    assert f.iloc[-60:].notna().all().all()


def test_negative_oil_price_gives_a_large_but_sane_return():
    prices = make_prices()
    prices.iloc[150, prices.columns.get_loc("CL=F")] = -37.0
    f = fe.compute_price_features(prices, pd.DataFrame({"brent": 50.0}, index=prices.index))
    assert -6 < f["wti_ret_1d"].iloc[150] < -2


def test_lag_estimate_fades_from_last_week_to_one_year_average():
    idx = pd.date_range("2024-01-01", periods=500)
    s = pd.Series(100.0, index=idx)
    s.iloc[-7:] = 200.0
    end = idx[-1] + pd.Timedelta(days=300)
    out = fe.extend_past_publication(s, end)
    year_avg = s.iloc[-365:].mean()

    pd.testing.assert_series_equal(out.loc[:idx[-1]], s, check_freq=False)
    assert out.index[-1] == end
    assert out.iloc[500] == pytest.approx(0.95 * 200 + 0.05 * year_avg)
    assert out.iloc[-1] == pytest.approx(year_avg, abs=0.01)
    assert out.iloc[500:].is_monotonic_decreasing


def test_published_data_is_left_alone():
    s = pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2025-01-01", periods=3))
    assert fe.extend_past_publication(s, s.index[-1]).equals(s)
