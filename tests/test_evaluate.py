import numpy as np
import pandas as pd

import evaluate as ev

IDX = pd.bdate_range("2008-05-12", "2026-12-24")


def test_calm_periods_stay_away_from_events():
    calm = ev.calm_periods(IDX)
    assert len(calm) > 100
    for day in ev.EVENTS.values():
        pos = IDX.searchsorted(pd.Timestamp(day))
        assert all(p.stop <= pos - 20 or p.start >= pos + 63 for p in calm)


def test_oil_impact_measures_move_from_close_before_event():
    oil = pd.DataFrame(np.log(100.0), index=IDX[:300], columns=["brent", "wti"])
    oil.iloc[200:] = np.log(130.0)
    impact = ev.oil_impact(oil)
    assert round(impact["brent_move"].iloc[200], 2) == 0.30
    assert impact["impact"].iloc[200] == "Major"
    assert impact["brent_move"].iloc[201] == 0


def test_event_table_reports_first_flagged_day():
    scores = pd.DataFrame(False, index=IDX, columns=list(ev.VIEWS.values()))
    start = IDX.searchsorted(pd.Timestamp(ev.EVENTS["2020 COVID crash"]))
    scores.iloc[start + 3, scores.columns.get_loc("anomaly_1y")] = True
    impact = pd.DataFrame({"brent_move": 0.1, "impact": "Major"}, index=IDX)
    row = ev.event_table(scores, impact).loc["2020 COVID crash"]
    assert row["1-year"] == "day 4"
    assert row["Quarter"] == "—"
