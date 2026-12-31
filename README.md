# Macro Risk Monitor

Shows how unusual today is for energy markets compared with the past. Every trading day it scores 17 signals across oil, gas, energy stocks, market volatility and the economy, and sums them up in one number from 0 to 100. It also shows which signals and areas are furthest from their usual level. It describes the current day and doesn't forecast.

**[Live Dashboard →](https://macro-risk-monitor.vercel.app)**

![Overview: the risk number, what shapes it, and stress by area](assets/overview.png)

| History | One area in detail |
|---|---|
| ![Risk score over the past year and stress by area](assets/history.png) | ![Oil: past year and its signals](assets/area-panel.png) |

<p align="center">
  <img src="assets/phone-overview.png" width="260" alt="Phone: overview">
  &nbsp;&nbsp;
  <img src="assets/phone-history.png" width="260" alt="Phone: history">
</p>

---

## What it does

Each trading day, the pipeline:
1. Ingests fresh data from two sources — market prices (yfinance) and macroeconomic indicators (FRED)
2. Engineers 17 features in a price block and a macro block
3. Combines two methods into a daily score
4. Rescores the previous 3 trading days, because Yahoo sometimes corrects prices after the first run
5. Stores results and serves them through an interactive dashboard

The dashboard answers one question: **is today's energy market environment unusual, and if so, why?**

---

## Anomaly detection approach

Two methods, each detecting a different type of anomaly:

| Method | Type | Detects |
|---|---|---|
| Isolation Forest | Trained model | Unusual combinations of signals |
| Rolling z-score | Statistical signal | Signals far from their own last 60 trading days |

**Isolation Forest** splits past days into groups again and again, at random. A day that ends up alone after only a few splits is unlike the others, so it counts as unusual. It is unsupervised and is refitted for each trading day on all data since 2008 up to that day.

**Rolling z-score** takes the most unusual signal of the price block and of the macro block, in either direction, and averages the two.

Both are rescaled to unit variance and combined with fixed weights (0.53 / 0.47). Only completed NYSE trading days are scored, each using only data available on that day.

The raw score starts near 0 and has no upper limit, so the web app also shows it as a **risk number from 0 to 100**: the share of days in the chosen period with a lower score.

| Level | Risk number | Large market moves, compared with an average day |
|---|---|---|
| Calm | below 40 | about a third as common |
| Normal | 40 to 90 | about average |
| Elevated | from 90 | more than twice as common |
| High | top 5% of the period | three to six times as common |

A large move is a 5-day move in the top 2.5% of everything seen up to that day, in oil, gas, energy stocks, volatility or credit. The levels are descriptive: the score uses some of the same prices, and risk rises gradually rather than jumping at a cut-off.

**Attribution** counts only what pushes the score up: SHAP TreeExplainer for the Isolation Forest, and the furthest signal of each block for the z-score, weighted by how much each part adds that day.

---

## Threshold design

The anomaly threshold is adaptive, not static. For each time window, the threshold is the 95th percentile of the scores given on earlier days within that window. This means "anomalous" is always defined relative to recent conditions — a day that would be unremarkable in 2008 may be anomalous in a calm 2015 market, and vice versa.

The 5-year window is grounded in policy cycles: within 5 years, a US administration changes or renews, a Chinese Five Year Plan completes, and OPEC+ has renegotiated its framework. The world is meaningfully different beyond this horizon.

---

## How it was tested

**Replay.** Every day since May 2008 was scored again using only data published by that day, with a model fitted only on earlier data and publication delays simulated. This matters: scoring the past with a model that has already seen the future makes any monitor look better than it is.

**Known crises.** The table shows the first trading day, out of 10, on which the risk level crossed its threshold. Events are grouped by how much oil prices really moved, not by the risk score, because a local event that barely touched energy markets should not count as a miss.

| Event | Impact on oil | Brent move | 1-year view | Quarter view |
|---|---|---|---|---|
| 2026 US-Israel strikes on Iran | Major | 42% | day 1 | day 1 |
| 2022 Russia-Ukraine invasion | Major | 32% | day 4 | day 5 |
| 2020 COVID crash | Major | 29% | day 1 | day 1 |
| 2021 Omicron | Major | 19% | day 1 | day 1 |
| 2025 Tariff shock | Major | 19% | day 1 | day 1 |
| 2019 Abqaiq drone attack | Major | 15% | day 1 | day 1 |
| 2011 Arab Spring (Libya) | Major | 13% | day 1 | day 1 |
| 2010 Flash Crash | Medium | 12% | day 1 | day 1 |
| 2023 SVB collapse | Medium | 12% | day 3 | day 1 |
| 2008 Lehman collapse | Medium | 9% | — | day 1 |
| 2023 Hamas attack | Minor | 9% | day 1 | day 1 |
| 2011 US debt downgrade | Minor | 5% | day 1 | day 1 |
| 2024 Iran-Israel escalation | Minor | 4% | day 1 | day 1 |

Major means the 10-day oil move was in the top 10% since 2007, medium the top 25%. The 2008 event falls before the 1-year view has enough history.

**False alarms.** Of 334 calm 10-day periods, 23% crossed the 1-year threshold and 38% the quarter one. The thresholds mark the top 5% of days by design, so a crossing means unusual conditions, not necessarily a crisis.

**Against a simple rule.** Compared with only watching the weekly WTI move, at the same share of calm periods flagged:

| Calm periods flagged | Risk score: major / other crises | Weekly WTI move: major / other crises |
|---|---|---|
| 5% | 4 of 7 / 3 of 6 | 6 of 7 / 1 of 6 |
| 10% | 6 of 7 / 4 of 6 | 6 of 7 / 3 of 6 |
| 20% | 7 of 7 / 5 of 6 | 6 of 7 / 3 of 6 |
| 30% | 7 of 7 / 5 of 6 | 6 of 7 / 3 of 6 |

The risk score has a small edge, except at the strictest setting, where the simple rule catches more major shocks. With 13 events, these differences are indicative only.

**Beyond oil.** Oil is only part of the picture, so the monitor was also checked against disruptions in five markets since August 2009. A disruption is a 5-day move in the top 2.5% of everything seen up to that day. The table shows how many the 1-year view flagged.

| Market | Risk score | Weekly WTI move |
|---|---|---|
| Oil | 15 of 20 | 18 of 20 |
| Volatility (VIX, OVX) | 27 of 40 | 18 of 40 |
| Energy equities | 13 of 18 | 11 of 18 |
| Credit | 8 of 10 | 8 of 10 |
| Natural gas | 11 of 30 | 7 of 30 |
| All, overlaps counted once | 24 of 40 | 15 of 40 |
| Calm periods flagged | 20% | 7% |

The risk score sees more than the oil price does, at the cost of more false alarms. Natural gas is the weak spot: only one of the 17 signals covers it.

**What the replay changed.** Before it, each day was compared with past scores that had benefited from hindsight, so current risk looked too low. On the 1-year view, 5 of 7 major shocks were flagged within 10 days, against 7 of 7 now. In a sample of 90 calm periods, flags rose from 6% to 30%. These earlier figures come from a one-off comparison and are not reproduced by the script.

```bash
python src/evaluate.py   # reproduces the tables above from the stored scores
```

### What it adds over VIX and oil

How many events each one catches on its own, when all three flag the same 10% of calm periods:

| Event | Risk score | VIX | Weekly WTI move |
|---|---|---|---|
| Known crises since 2010 | 10 of 12 | 6 of 12 | 9 of 12 |
| Large weekly moves in credit | 3 of 5 | 2 of 5 | 3 of 5 |
| Large weekly moves in energy equities | 9 of 21 | 12 of 21 | 9 of 21 |
| Large weekly moves in natural gas | 4 of 47 | 10 of 47 | 8 of 47 |

The score catches more known crises than VIX, but only one more than the oil price. On ordinary large moves it is no better than the weekly oil move, and VIX does better on energy equities and gas.

On 117 of its 247 high days (top 5% of the past year), neither VIX nor oil was at its own high level. The next 10 days were 1% to 9% rougher than after other quiet days, which is within chance, and a large move followed 32% of them against 28%. So the score describes how unusual today is and which signals make it so, not what comes next.

```bash
python src/compare_simple.py   # reproduces this comparison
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
| Experiment tracking | MLflow | Params, metrics, model artifacts |
| Earlier dashboard | Streamlit + Plotly | Still online, replaced by the web app |
| Web app | Next.js, TypeScript | Live dashboard in `web/`, hosted on Vercel, reads JSON files written by `src/export_web.py` |

---

## Data sources

| Source | Data | From |
|---|---|---|
| yfinance | WTI, nat gas, XLE, XOP, OVX, VIX | 2007 |
| FRED | Brent, fed rate, yield curve, HY spread, DXY, CPI | 1987 |

---

## Known limitations and future development

**Current limitations:**
- The score reflects disruption across several markets. In a check of 40 large-move episodes since 2009, it flagged all 11 that spread over two or more markets, but only 13 of the 29 in a single market. Natural gas is the most common miss
- The risk number changes a lot from day to day, so one day is best read together with the last few weeks
- Unusually low values count as well as high ones, so a very low VIX raises the score slightly
- Scores from 2008 and 2009 are less reliable, because the model had little history to compare with
- Training window starts in 2008, bounded by OVX inception — the 2008 crisis is less well-represented in volatility features than later crises
- Past scores were rebuilt by replaying history with publication delays simulated, but later data revisions could not be undone
- The model is retrained daily on the full window — there is no concept drift detection or model versioning beyond MLflow logging

**Planned improvements:**
- Adaptive contamination parameter — currently fixed at 5%, could be estimated from the rolling anomaly rate
- Alert system — email or Slack notification when any anomaly flag is triggered
- Extended data sources — natural gas storage, tanker tracking data, energy equity options flow
- REST API — expose daily scores and historical data programmatically for integration with other systems

---

## What was removed

The first version had 19 signals and three methods. Two parts did not earn their place, so the model was made simpler. It works about as well as before: 24 of 40 large-move episodes flagged instead of 22, and 20% of calm periods instead of 19%. These figures include the rate correction below.

- **Change point detection.** It looked for lasting regime shifts in weekly data, had a 25% weight and added nothing measurable. It also noticed shifts late, while the monitor asks about today.
- **Geopolitical risk index (AI-GPR).** It is published up to a month late, and large market moves were about as common on its unusual days as on any other.

One signal was also corrected. The Fed rate moves in steps, so its level looked unusual for months after each change, and daily wobbles of 0.01 counted too. Now only a change of at least 0.1 points counts, for one week.

---

## What I tried and rejected

These ideas were tested against the earlier 19-signal version, and kept only if they clearly beat it. The first three were judged on big oil shocks picked by price moves alone: 20 since 2009, or 18 since 2014 for GDELT, whose daily files start in 2013. Rechecking them on all five markets did not change the decisions.

- **Counting only bad moves.** Falling volatility or narrowing credit spreads no longer raised the score. It caught the same 15 of 20 shocks, with slightly fewer calm periods flagged (17% against 20%). At equal false alarm rates it was no better.
- **A faster signal instead of change point detection.** A volatility jump signal also caught 15 of 20. Its small edge was within the range of chance. Dropping the third signal entirely changed almost nothing, so change point detection adds little to detection today.
- **GDELT conflict news instead of AI-GPR.** GDELT is daily, while AI-GPR arrives up to a month late, and it reacted strongly to Ukraine, Hamas and the Iran strikes. But most oil shocks came without a jump in conflict news: shocks caught fell from 14 to 10 of 18.
- **Expanding from 19 to 25 signals.** Weekly moves and volatility for gas and energy equities, weekly jumps in VIX and OVX, changes instead of levels for the Fed rate and inflation, and a volatility jump instead of change point detection. Calm periods flagged fell from 17% to 7%, with 21 instead of 22 of 39 disruptions caught (a slightly different set of periods from the table above, because its scores start later). But it reacted later: day 5 instead of day 1 for the 2026 strikes on Iran, and never earlier on any disruption both versions caught. A monitor of today's risk should react on day 1, so it was rejected.

- **Other z-score windows.** 20, 40, 90, 120 and 250 days separated large-move days no better than 60.

These experiments and the five-market check were one-off tests on few events, and their scripts are not part of this repo.

---

## Rebuilding past scores

```bash
python src/backfill.py --start 2026-12-10   # replay from a date
python src/backfill.py                      # full history, about 30 minutes of CPU time
```

---

## Web app

```bash
python src/export_web.py    # writes web/data, read-only on S3
cd web && npm install && npm run dev
```

The daily pipeline runs the export after scoring and commits the files, so the app always has the latest trading day.

---

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

Tests use synthetic data and never touch S3. GitHub Actions runs them on every push to `main`.

---

## Author
Aleksej Talstou  
[LinkedIn](https://www.linkedin.com/in/aliaxey-talstou/) | [GitHub](https://github.com/altal3000)