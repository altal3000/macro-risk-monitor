# Macro Risk Monitor

Daily anomaly detection for energy markets. Monitors 19 signals across oil and gas prices, equity markets, macroeconomic indicators, and geopolitical risk to detect unusual market conditions as they emerge.

**[Live Dashboard →](https://macro-risk-monitor.streamlit.app/)**

![Dashboard](assets/dashboard.png)

---

## What it does

Each trading day, the pipeline:
1. Ingests fresh data from three sources — energy prices (yfinance), macroeconomic indicators (FRED), geopolitical risk index (AI-GPR)
2. Engineers 19 features across price, macro, and geopolitical signal blocks
3. Combines three signals into a daily anomaly score
4. Rescores the previous 3 trading days, because Yahoo sometimes corrects prices after the first run
5. Stores results and serves them through an interactive dashboard

The dashboard answers one question: **is today's energy market environment unusual, and if so, why?**

---

## Anomaly detection approach

Three complementary signals, each detecting a different type of anomaly:

| Signal | Type | Detects |
|---|---|---|
| Isolation Forest | Trained model | Multi-dimensional structural anomalies |
| Rolling z-score | Statistical signal | Univariate distributional deviations |
| Change point (ruptures) | Algorithmic signal | Regime shifts over time |

Scores are combined into a single daily anomaly score using fixed weights (0.4 / 0.35 / 0.25), after rescaling each signal to unit variance so the weights reflect real influence. Only completed NYSE trading days are scored. A detected regime shift fades with a 20-trading-day half-life. Each day is scored using only data available on that day. Only IsolationForest has learnable parameters — z-score and change point are deterministic signal processors applied consistently each day.

Feature attribution covers 75% of the score — the IsolationForest component via SHAP TreeExplainer, and the z-score component via per-feature statistical deviation. The remaining 25% from change point detection is not decomposable to individual feature contributions.

---

## Threshold design

The anomaly threshold is adaptive, not static. For each time window, the threshold is the 95th percentile of the scores given on earlier days within that window. This means "anomalous" is always defined relative to recent conditions — a day that would be unremarkable in 2008 may be anomalous in a calm 2015 market, and vice versa.

The 5-year window is grounded in geopolitical policy cycles: within 5 years, a US administration changes or renews, a Chinese Five Year Plan completes, and OPEC+ has renegotiated its framework. The world is meaningfully different beyond this horizon.

---

## How it was tested

**Replay.** Every day since May 2008 was scored again using only data published by that day, with a model fitted only on earlier data and publication delays simulated. This matters: scoring the past with a model that has already seen the future makes any monitor look better than it is.

**Known crises.** The table shows the first trading day, out of 10, on which the risk level crossed its threshold. Events are grouped by how much oil prices really moved, not by the risk score, because a local event that barely touched energy markets should not count as a miss.

| Event | Impact on oil | Brent move | 1-year view | Quarter view |
|---|---|---|---|---|
| 2026 US-Israel strikes on Iran | Major | 42% | day 1 | day 1 |
| 2022 Russia-Ukraine invasion | Major | 32% | day 4 | day 7 |
| 2020 COVID crash | Major | 29% | day 1 | day 1 |
| 2021 Omicron | Major | 19% | day 1 | day 1 |
| 2025 Tariff shock | Major | 19% | day 1 | day 1 |
| 2019 Abqaiq drone attack | Major | 15% | day 1 | day 1 |
| 2011 Arab Spring (Libya) | Major | 13% | day 1 | day 1 |
| 2010 Flash Crash | Medium | 12% | day 1 | day 1 |
| 2023 SVB collapse | Medium | 12% | day 2 | day 1 |
| 2008 Lehman collapse | Medium | 9% | — | day 1 |
| 2023 Hamas attack | Minor | 9% | day 1 | day 1 |
| 2011 US debt downgrade | Minor | 5% | day 1 | day 1 |
| 2024 Iran-Israel escalation | Minor | 4% | day 1 | day 1 |

Major means the 10-day oil move was in the top 10% since 2007, medium the top 25%. The 2008 event falls before the 1-year view has enough history.

**False alarms.** Of 334 calm 10-day periods, 23% crossed the 1-year threshold and 43% the quarter one. The thresholds mark the top 5% of days by design, so a crossing means unusual conditions, not necessarily a crisis.

**Against a simple rule.** Compared with only watching the weekly WTI move, at the same share of calm periods flagged:

| Calm periods flagged | Risk score: major / other crises | Weekly WTI move: major / other crises |
|---|---|---|
| 5% | 4 of 7 / 3 of 6 | 6 of 7 / 1 of 6 |
| 10% | 7 of 7 / 4 of 6 | 6 of 7 / 3 of 6 |
| 20% | 7 of 7 / 4 of 6 | 6 of 7 / 3 of 6 |
| 30% | 7 of 7 / 5 of 6 | 6 of 7 / 3 of 6 |

The risk score has a small edge, except at the strictest setting, where the simple rule catches more major shocks. With 13 events, these differences are indicative only.

**Beyond oil.** Oil is only part of the picture, so the monitor was also checked against disruptions in five markets since August 2009. A disruption is a 5-day move in the top 2.5% of everything seen up to that day. The table shows how many the 1-year view flagged.

| Market | Risk score | Weekly WTI move |
|---|---|---|
| Oil | 15 of 20 | 18 of 20 |
| Volatility (VIX, OVX) | 27 of 40 | 18 of 40 |
| Energy equities | 12 of 18 | 11 of 18 |
| Credit | 8 of 10 | 8 of 10 |
| Natural gas | 8 of 30 | 7 of 30 |
| All, overlaps counted once | 22 of 40 | 15 of 40 |
| Calm periods flagged | 19% | 7% |

The risk score sees more than the oil price does, at the cost of more false alarms. Natural gas is the weak spot: only one of the 19 signals covers it.

**What the replay changed.** Before it, each day was compared with past scores that had benefited from hindsight, so current risk looked too low. On the 1-year view, 5 of 7 major shocks were flagged within 10 days, against 7 of 7 now. In a sample of 90 calm periods, flags rose from 6% to 30%. These earlier figures come from a one-off comparison and are not reproduced by the script.

```bash
python src/evaluate.py   # reproduces the tables above from the stored scores
```

---

## Stack

| Layer | Tool | Why |
|---|---|---|
| Orchestration | GitHub Actions | Zero-infrastructure daily batch |
| Raw storage | AWS S3 (parquet) | Durable append-only source data |
| Feature storage | AWS S3 + DuckDB | Fast local OLAP on scored output |
| Market calendar | exchange_calendars | NYSE holiday handling |
| ML | scikit-learn IsolationForest | Trained anomaly detection component |
| Z-score | pandas rolling | Deterministic statistical deviation signal |
| Change point | ruptures Pelt RBF | Deterministic regime shift signal |
| Experiment tracking | MLflow | Params, metrics, model artifacts |
| Dashboard | Streamlit + Plotly | Primary output layer |

---

## Data sources

| Source | Data | From |
|---|---|---|
| yfinance | WTI, nat gas, XLE, XOP, OVX, VIX | 2007 |
| FRED | Brent, fed rate, yield curve, HY spread, DXY, CPI | 1987 |
| AI-GPR (Iacoviello & Tong, 2026) | Geopolitical risk index, oil-specific sub-index | 1985 |

---

## Known limitations and future development

**Current limitations:**
- Geopolitical risk index (AI-GPR) has a publication lag — missing days are estimated by fading from the last published week toward the 1-year average, so geopolitical events since the last publication are not reflected in the score.
- Training window starts in 2007, bounded by OVX inception — the 2008 crisis is less well-represented in volatility features than later crises
- Past scores were rebuilt by replaying history with publication delays simulated, but later data revisions could not be undone
- A regime shift only becomes detectable some weeks after it starts, so change point detection adds little on the first days of a crisis
- Change point detection has a 25% weight in the anomaly score but cannot be decomposed to individual feature contributions
- The model is retrained daily on the full window — there is no concept drift detection or model versioning beyond MLflow logging

**Planned improvements:**
- Find a more timely geopolitical source than AI-GPR that also tracks oil shocks (GDELT did not, see above)
- Adaptive contamination parameter — currently fixed at 5%, could be estimated from the rolling anomaly rate
- Full feature attribution — decompose change point contributions alongside IsolationForest and z-score
- Alert system — email or Slack notification when any anomaly flag is triggered
- Extended data sources — natural gas storage, tanker tracking data, energy equity options flow
- REST API — expose daily scores and historical data programmatically for integration with other systems

---

## What I tried and rejected

Each idea was replayed the same way and kept only if it clearly beat the current model. The first three were judged on big oil shocks picked by price moves alone: 20 since 2009, or 18 since 2014 for GDELT, whose daily files start in 2013. Rechecking them on all five markets did not change the decisions.

- **Counting only bad moves.** Falling volatility or narrowing credit spreads no longer raised the score. It caught the same 15 of 20 shocks, with slightly fewer calm periods flagged (17% against 20%). At equal false alarm rates it was no better.
- **A faster signal instead of change point detection.** A volatility jump signal also caught 15 of 20. Its small edge was within the range of chance. Dropping the third signal entirely changed almost nothing, so change point detection adds little to detection today.
- **GDELT conflict news instead of AI-GPR.** GDELT is daily, while AI-GPR arrives up to a month late, and it reacted strongly to Ukraine, Hamas and the Iran strikes. But most oil shocks came without a jump in conflict news: shocks caught fell from 14 to 10 of 18.
- **Expanding from 19 to 25 signals.** Weekly moves and volatility for gas and energy equities, weekly jumps in VIX and OVX, changes instead of levels for the Fed rate and inflation, and a volatility jump instead of change point detection. Calm periods flagged fell from 17% to 7%, with 21 instead of 22 of 39 disruptions caught (a slightly different set of periods from the table above, because its scores start later). But it reacted later: day 5 instead of day 1 for the 2026 strikes on Iran, and never earlier on any disruption both versions caught. A monitor of today's risk should react on day 1, so it was rejected.

These experiments and the five-market check were one-off tests on few events, and their scripts are not part of this repo.

---

## Rebuilding past scores

```bash
python src/backfill.py --start 2026-12-10   # replay from a date
python src/backfill.py                      # full history, several hours of CPU time
```

---

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

Tests use synthetic data and never touch S3. GitHub Actions runs them on every push to `main`.

---

## References

Iacoviello, M. and Tong, J. (2026). "The AI-GPR Index: Measuring Geopolitical Risk using Artificial Intelligence." Working Paper, Federal Reserve Board of Governors.

---

## Author
Aleksej Talstou  
[LinkedIn](https://www.linkedin.com/in/aliaxey-talstou/) | [GitHub](https://github.com/altal3000)