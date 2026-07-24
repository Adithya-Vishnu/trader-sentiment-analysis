# Trader performance vs Bitcoin market sentiment

Primetrade.ai data science assignment.

Analysis of 211,224 Hyperliquid fills (32 accounts, 246 coins, May 2023 – May 2025)
against the Bitcoin Fear & Greed Index, looking at how market sentiment relates to
trader performance and behaviour.

Full write-up in [`ds_report.pdf`](ds_report.pdf). Notebook walkthrough in
[`trader_sentiment_analysis.ipynb`](trader_sentiment_analysis.ipynb).

## What I found

Sentiment is related to performance, but weakly. Kruskal-Wallis gives p = 0.0014 across
the five regimes, so the difference is real, but ε² = 0.006 means it explains about 0.6%
of the variance in daily PnL. Worth knowing, not worth trading on by itself.

The more interesting results were:

- **The pattern is U-shaped.** Extreme Greed had the highest median daily PnL ($1,039),
  Extreme Fear was second ($916), and Neutral was worst ($443). Both tails beat the
  middle, which suggests volatility rather than sentiment direction is what pays.
- **Traders shift direction, not size.** Median trade size doesn't differ across regimes
  (p = 0.178) but directional bias does (p = 0.027). These accounts go long into fear and
  short into greed.
- **Trade frequency nearly doubles in Extreme Fear** (27 opens/day vs ~16) while win rate
  drops to its lowest (0.78). Looks like overtrading under stress.
- **Own behaviour beats sentiment as a predictor.** In a held-out model, position notional
  (0.080), trade count (0.060) and trade size (0.053) all outrank the sentiment index
  (0.020).
- The association survives lagging (p = 0.00032), so it isn't purely contemporaneous.

Practical read: sentiment works as a regime filter for sizing, not as an entry signal.

## Data quality issues

Four problems in the raw data, each of which would have silently produced wrong answers:

1. **The epoch `Timestamp` column has 7 unique values across 211,224 rows.** Excel wrote
   it in scientific notation and rounded to three significant figures. `Trade ID` is
   corrupted the same way. Both dropped; `Timestamp IST` used instead.
2. **Dates are DD-MM-YYYY**, and pandas infers month-first for ambiguous values, which
   would silently swap roughly 40% of rows onto the wrong day's sentiment. Explicit format
   string used.
3. **Fear & Greed is stamped 00:00 UTC, trades are IST.** Anything between 00:00 and 05:30
   IST joins to the wrong regime unless you convert first.
4. **50.6% of `Closed PnL` is structurally zero** because PnL realises on closing fills.
   My first rule was perp-only and the build audit caught that it was dropping spot sells,
   which realise too — $2.9M, 28% of total PnL. The corrected rule captures 100% of the
   $10.3M.

## Method notes

- **Aggregated to account-day** (n = 1,724) rather than per trade. One account is 19% of
  all fills, so per-trade tests would largely be measuring one trader.
- **Non-parametric throughout.** Skewness 6.48, excess kurtosis 95.2, Shapiro-Wilk
  p = 8.8×10⁻⁶³, mean 8.4× the median. A t-test would have been invalid.
- Holm-Bonferroni correction across the 10 pairwise comparisons.
- Effect sizes (ε², Cliff's delta) reported next to every p-value, because at this sample
  size significance on its own doesn't tell you much.
- Permutation importance computed out-of-sample.

## Layout

```
scripts/
  00_recon.py           schema checks, read-only
  01_recon_dates.py     date format and join overlap validation
  02_build_clean.py     clean -> join -> feature engineering
  03_analysis.py        hypothesis tests, effect sizes, bootstrap CIs
  04_charts_ml.py       KMeans archetypes, gradient boosting, charts
  05_make_notebook.py   builds the notebook
  06_make_pdf.py        renders the report
data_processed/         parquet tables (gitignored, regenerate from scripts)
csv_files/              result tables
outputs/                charts and analysis logs
```

## Running it

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn statsmodels pyarrow
```

With `historical_data.csv` and `fear_greed_index.csv` in the repo root:

```bash
python scripts/00_recon.py && python scripts/01_recon_dates.py && python scripts/02_build_clean.py && python scripts/03_analysis.py && python scripts/04_charts_ml.py
```

Seeded at 42 throughout, so it reproduces exactly.

## Caveats

The big one is survivorship bias: 29 of 32 accounts are net profitable, totalling
+$10.3M. That's a curated set of largely successful traders, not a representative sample,
and everything here is conditional on that. Beyond it: regimes are highly autocorrelated
so the p-values are optimistic, Extreme Fear only covers 14 trading days, there's no
leverage column despite the brief listing one, and the sample spans a single mostly
bullish cycle.
