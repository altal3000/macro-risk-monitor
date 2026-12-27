import logging

import numpy as np
import pandas as pd

import train_score as ts


def test_drivers_count_only_what_pushes_the_score_up():
    logging.disable(logging.INFO)
    rng = np.random.default_rng(3)
    df  = pd.DataFrame(rng.normal(size=(300, len(ts.ALL_FEATURES))), columns=ts.ALL_FEATURES,
                       index=pd.bdate_range("2024-01-01", periods=300))
    df["data_quality_score"] = 1.0
    df.iloc[-1, :len(ts.ALL_FEATURES)] = 0.0   # an ordinary day
    df.loc[df.index[-1], "ng_ret_1d"] = 9.0    # except for one signal

    drivers = ts.score_last_day(df, n_jobs=1)["top_drivers"]

    assert drivers.idxmax() == "ng_ret_1d" and drivers["ng_ret_1d"] > 0.6
    assert (drivers >= 0).all() and np.isclose(drivers.sum(), 1)
    # Signals at their typical value pull the day towards normal, so most get nothing
    assert (drivers == 0).sum() > len(ts.ALL_FEATURES) / 2
