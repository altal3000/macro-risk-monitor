"""Does the risk score add anything over just watching VIX or the oil price? Read-only."""
import logging

import numpy as np
import pandas as pd

import evaluate as ev
import train_score as ts

YEAR   = ts.ROLLING_WINDOWS["1y"]
WINDOW = ev.WINDOW
SHARES = (0.05, 0.10, 0.20, 0.30)  # calm periods flagged


def rank_1y(s: pd.Series) -> pd.Series:
    return s.rolling(YEAR, min_periods=126).rank(pct=True)


# --- Weekly moves in the top 2.5% of everything seen up to that day ---
def large_moves(move: pd.Series) -> pd.Series:
    move = move.abs()
    return move > move.expanding(500).quantile(0.975).shift(1)


def first_days(large: pd.Series) -> list:
    starts = []
    for pos in np.flatnonzero(large):
        if not starts or pos - starts[-1] > 20:
            starts.append(pos)
    return starts


# --- Events caught when every signal flags the same share of calm periods ---
def caught(signals: pd.DataFrame, starts: list) -> pd.DataFrame:
    near = np.zeros(len(signals), bool)
    for pos in starts:
        near[max(0, pos - 20):pos + 63] = True
    calm = [slice(i, i + WINDOW) for i in range(YEAR, len(signals) - WINDOW, WINDOW) if not near[i:i + WINDOW].any()]
    events = [slice(pos, pos + WINDOW) for pos in starts if pos >= 126]
    table = {f"{share:.0%}": {name: ev.caught_at_equal_false_alarms(signals[name], events, calm, share) for name in signals}
             for share in SHARES}
    return pd.DataFrame(table).T.assign(events=len(events))


# --- What follows days that only the score calls high ---
def after_quiet_high_days(signals: pd.DataFrame, daily: pd.DataFrame, large: pd.DataFrame) -> None:
    quiet = signals.notna().all(axis=1) & (signals["VIX"] < 0.95) & (signals["Weekly WTI move"] < 0.95)
    high  = signals["Risk score"] >= 0.95
    rough = np.log((daily ** 2).rolling(WINDOW).mean() ** 0.5).shift(-WINDOW)  # the next 10 days
    follow = (large.shift(-(WINDOW + 4)).rolling(WINDOW).max() > 0).any(axis=1).astype(float)
    follow[:500] = np.nan
    follow[-(WINDOW + 4):] = np.nan
    outcomes = rough.assign(**{"large move follows": follow})

    rng = np.random.default_rng(0)
    print(f"\nDays with a high score while VIX and oil are quiet: {(quiet & high).sum()} of {high.sum()} high days")
    for name in outcomes:
        use = quiet & outcomes[name].notna()
        y, flag = outcomes.loc[use, name].to_numpy(), high[use].to_numpy()

        def gap(f):
            return y[f].mean() - y[~f].mean()

        # Shifting the flags in time keeps their clusters, unlike shuffling them
        chance = np.array([gap(np.roll(flag, k)) for k in rng.integers(60, len(flag) - 60, 2000)])
        p = ((chance >= gap(flag)).sum() + 1) / (len(chance) + 1)
        text = (f"{y[flag].mean():.0%} against {y[~flag].mean():.0%} on other quiet days" if name == outcomes.columns[-1]
                else f"{np.exp(gap(flag)) - 1:+.0%} rougher over the next {WINDOW} days")
        print(f"  {name:<18} {text}  (p = {p:.2f})")
    print(f"  For reference, a large move follows {follow[signals['VIX'] >= 0.95].mean():.0%} of days with a high VIX")


if __name__ == "__main__":
    logging.disable(logging.INFO)
    scores = ev.load_scores()["risk_score"]
    days   = scores.index
    vix    = ev.load_latest_raw("yfinance")["^VIX"].reindex(days).ffill()
    wti    = ev.load_oil()["wti"].diff(5).abs().reindex(days).ffill()
    f      = ts.load_features().reindex(days)

    signals = pd.DataFrame({"Risk score": rank_1y(scores), "VIX": rank_1y(vix), "Weekly WTI move": rank_1y(wti)})
    daily   = pd.DataFrame({"Oil": f["brent_ret_1d"], "Energy equities": f["xle_ret_1d"],
                            "Natural gas": f["ng_ret_1d"], "Credit": f["hy_spread"].diff()})
    large   = daily.rolling(5).sum().apply(large_moves)

    print(f"Agreement with the risk score (rank correlation): "
          f"VIX {signals.corr('spearman').iloc[0, 1]:.2f}, WTI {signals.corr('spearman').iloc[0, 2]:.2f}")
    print("\nCaught at the same share of calm periods flagged")
    groups = {"Known crises": sorted(days.searchsorted(pd.Timestamp(d)) for d in ev.EVENTS.values())}
    groups |= {f"Large moves, {m.lower()}": first_days(large[m]) for m in ("Credit", "Energy equities", "Natural gas")}
    for name, starts in groups.items():
        print(f"\n{name}\n{caught(signals, starts).to_string()}")
    after_quiet_high_days(signals, daily, large)
