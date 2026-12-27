import numpy as np
import pandas as pd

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


def test_rate_change_counts_for_a_week_and_daily_noise_does_not():
    days = pd.date_range("2025-01-01", periods=200)
    fred = pd.DataFrame({c: 1.0 for c in ["yield_curve", "hy_spread", "cpi", "dxy"]}, index=days)
    fred["fed_rate"] = 3.63
    fred.iloc[50:55, fred.columns.get_loc("fed_rate")] = 3.62
    fred.iloc[100:, fred.columns.get_loc("fed_rate")] = 3.88
    change = fe.compute_macro_features(fred)["fed_rate_chg_5d"]
    assert list(change.index[change != 0]) == list(days[100:107])
    assert np.isclose(change.iloc[100], 0.25)
