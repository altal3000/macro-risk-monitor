import json

import numpy as np
import pandas as pd
import pytest

import export_web as ew
import train_score as ts


@pytest.fixture
def history():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2023-01-02", periods=300)
    df = pd.DataFrame(rng.normal(size=(300, len(ts.ALL_FEATURES))), index=idx, columns=ts.ALL_FEATURES)
    return df


def test_every_signal_belongs_to_one_area_and_has_a_name():
    signals = [s for group in ew.AREAS.values() for s in group]
    assert sorted(signals) == sorted(ts.ALL_FEATURES)
    assert set(ew.SIGNAL_NAMES) == set(ts.ALL_FEATURES)


def test_future_data_cannot_change_area_levels(history):
    df = history
    day = df.index[280]
    before = ew.area_levels(ew.signal_distances(df)).loc[:day]
    df = df.copy()
    df.loc[df.index > day] += 100
    after = ew.area_levels(ew.signal_distances(df)).loc[:day]
    assert before.notna().any().all()
    pd.testing.assert_frame_equal(before, after)


def test_only_the_shocked_area_is_stressed(history):
    df = history
    df.iloc[-1, df.columns.get_loc("ng_ret_1d")] = 50
    levels = ew.area_levels(ew.signal_distances(df)).iloc[-1]
    assert levels["Gas"] == 100
    assert (levels.drop("Gas") < 100).all()


def test_risk_index_for_each_period():
    scores = pd.DataFrame({"risk_score": np.arange(400.0), "anomaly_qtr": False, "anomaly_1y": False,
                           "anomaly_5y": False, "anomaly_static": True}, index=pd.bdate_range("2023-01-02", periods=400))
    scores.iloc[-25:-1, 0] = 1000.0  # a stormy month that ends today
    index = ew.risk_index(scores)
    assert [index[p]["value"] for p in ew.PERIODS] == [60, 90, 94, 94]
    assert [index[p]["level"] for p in ew.PERIODS] == ["normal", "elevated", "elevated", "high"]
    assert all(len(index[p]["recent"]) == 30 and index[p]["recent"][-1] == index[p]["value"] for p in ew.PERIODS)
    scores.iloc[-1, 0] = 5000.0  # a later day never changes the earlier ones
    assert ew.risk_index(scores)["year"]["recent"][:-1] == index["year"]["recent"][:-1]


def test_risk_level_follows_the_alarm():
    assert ew.risk_level(True, 50) == "high"
    assert [ew.risk_level(False, r) for r in (39, 40, 89, 90)] == ["calm", "normal", "normal", "elevated"]


def test_export_matches_the_stored_score(history):
    df = history
    distances = ew.signal_distances(df)
    rng = np.random.default_rng(1)
    scores = pd.DataFrame({"risk_score": rng.random(300), "threshold_static": np.nan, "anomaly_1y": False, "anomaly_static": False,
                           "anomaly_qtr": False, "anomaly_5y": False,
                           "top_driver_values": "{'ng_ret_1d': 0.4, 'vix_zscore': 0.2}"}, index=df.index)
    scores.iloc[-1, :4] = [2.0, 1.5, True, True]
    today, hist = ew.build(scores, distances, df, [])
    assert (today["score"], today["index"]["year"]["level"], hist["line"][-1]) == (2.0, "high", 1.5)
    assert [d["share"] for d in today["drivers"]] == [40, 20]
    assert hist["ordinary"][-1] == round(scores["risk_score"].median(), 2) and hist["ordinary"][0] is None
    assert hist["score"][-1] == today["score"] and len(hist["dates"]) == 300
    assert hist["anomalies"] == [{"date": hist["dates"][-1], "score": 2.0,
                                  "drivers": [["Natural gas daily move", 40], ["Market fear index (VIX)", 20]]}]
    gas = today["details"]["Gas"][0]
    assert gas["name"] == "Natural gas daily move" and len(gas["recent"]) == 63
    assert gas["value"] == f"{df['ng_ret_1d'].iloc[-1]:+.1%}"
    assert sum(len(signals) for signals in today["details"].values()) == len(ts.ALL_FEATURES)
    json.dumps([today, hist], allow_nan=False)


def test_signals_are_shown_as_people_know_them(history):
    df = history
    days  = df.index
    prices = pd.DataFrame({"^VIX": 20.0, "^OVX": 40.0}, index=days)
    prices.iloc[-1] = [14.8, np.nan]  # a missing last price falls back to the day before
    shown = ew.readable_signals(df, prices, pd.DataFrame({"dxy": 125.0, "fed_rate": 4.14}, index=days))
    assert list(shown[["vix_zscore", "ovx_zscore", "dxy_zscore", "fed_rate_chg_5d"]].iloc[-1]) == [14.8, 40.0, 125.0, 4.14]
    assert np.isclose(shown["ng_ret_1d"].iloc[-1], np.exp(df["ng_ret_1d"].iloc[-1]) - 1)
    assert ew.against_average(shown["vix_zscore"])["direction"] == "below"
