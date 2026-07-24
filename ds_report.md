# Trader Performance vs Bitcoin Market Sentiment

Primetrade.ai — Data Science assignment

211,224 Hyperliquid fills across 32 accounts and 246 coins, May 2023 to May 2025,
joined to the daily Bitcoin Fear & Greed Index (2,644 daily observations). 479 of 480
trading days matched.

---

## Summary

Sentiment does relate to trader performance, but the effect is much smaller than the
framing of the question suggests. Kruskal-Wallis across the five regimes gives
p = 0.0014, so the difference is real. The effect size is ε² = 0.006, meaning sentiment
accounts for about 0.6% of the variance in daily PnL. That is not something you can
trade on its own.

Three things I found more useful than the headline:

The relationship is U-shaped, and it runs the opposite way to the usual contrarian
story. Extreme Greed produced the highest median daily PnL at $1,039 and Extreme Fear
came second at $916, but Neutral was the worst regime to be trading in at $443. If
sentiment direction were what mattered you would not expect both tails to beat the
middle. Volatility looks like the compensated factor here, not fear or greed as such.

Traders changed how they positioned, not how much they risked. Median trade size does
not differ significantly across regimes (p = 0.178). Directional bias does (p = 0.027):
these accounts lean long into fear and short into greed, and they roughly double their
trade count during Extreme Fear while their win rate falls to its lowest.

A trader's own behaviour predicts their profitability far better than sentiment does. In
a held-out gradient boosting model (AUC 0.68), position notional, trade count and trade
size all rank above the sentiment index, which comes fourth at about a quarter the
importance of notional.

For a desk, the practical read is that sentiment works as a regime filter for sizing and
dispersion expectations, and does not work as an entry signal.

---

## 1. Data quality

I spent the first pass on integrity rather than analysis, which turned out to be the
right call. Four problems, any one of which would have quietly produced wrong answers.

**The epoch `Timestamp` column is unusable.** It has 7 unique values across 211,224 rows.
Every value looks like `1730000000000.0`. Whoever exported this file let Excel write the
epoch in scientific notation, which rounded it to three significant figures. `Trade ID`
is corrupted the same way (2,810 unique values for 211,224 rows). I dropped both and used
`Timestamp IST`, which survived because it is a formatted string.

**Dates are DD-MM-YYYY and pandas guesses wrong.** Field one reaches 31, so the format is
unambiguous once you check. If you let pandas infer it, it assumes month-first for any
date where both fields are ≤ 12 and silently swaps them. On this file that is roughly 40%
of rows, each one joined to the wrong day's sentiment, with no error raised. I passed an
explicit format string so a malformed row fails loudly instead.

**Timezone mismatch between the two files.** The Fear & Greed Index is stamped at 00:00
UTC. Trade times are IST, which is UTC+5:30. Deriving a date from the IST timestamp and
joining it to a UTC-dated index misattributes every trade between 00:00 and 05:30 IST to
the previous day's regime. I localise to Asia/Kolkata, convert to UTC, and join on the UTC
calendar date.

**Half the PnL column is structurally zero.** 50.6% of `Closed PnL` values are exactly 0,
because on a perpetual, PnL realises on the fill that closes the position, not the one
that opens it. Any `groupby(sentiment).mean()` over all rows is averaging real outcomes
against a pile of zeros that carry no information.

My first version of the fix was perp-only: treat `Close Long`, `Close Short`, the flips
and the forced events as realising. The build audit flagged 19,646 rows that were not
marked realised but had non-zero PnL, all of them spot `Sell`. Spot sells realise PnL too.
That was $2.9M, about 28% of the total, which I would have thrown away. I redefined the
rule around whether a fill closes exposure rather than whether it is a perp. The audit
now confirms the rule captures $10,296,959 of $10,296,959, with no non-realised row
carrying non-zero PnL.

One note on the brief: it lists a `leverage` column. There isn't one in the data. I built
a sizing proxy from `Size USD` against `Start Position × price`, but margin and equity
aren't in the file, so this is position sizing relative to existing exposure and not
account leverage. I have not treated it as leverage anywhere in the analysis.

---

## 2. Method

**Unit of analysis.** I aggregated to account-day (n = 1,724) rather than working per
trade. One account accounts for 19% of all fills and the top eight for about 68%, so
per-trade tests would substantially be measuring one trader. Account-day gives each
account-day equal weight. I built account-level and account-regime tables too, since the
three answer different questions and can disagree.

**Test selection.** Daily PnL has skewness 6.48 and excess kurtosis 95.2, and Shapiro-Wilk
returns p = 8.8×10⁻⁶³. The mean is 8.4 times the median. Normality is not a close call
here, so parametric tests are out:

- Kruskal-Wallis for the five-regime omnibus test
- Mann-Whitney U pairwise, Holm-Bonferroni corrected across the 10 comparisons
- Cliff's delta for effect size, since Cohen's d assumes the normality we just ruled out
- Bootstrap percentile intervals for medians, 5,000 resamples
- Spearman and Kendall rather than Pearson

Everything is seeded at 42 and the pipeline regenerates identically from the raw CSVs.

---

## 3. Results

### 3.1 Performance by regime

| Regime | Trading days | Account-days | Median PnL | 95% CI | Win rate | Total PnL |
|---|---|---|---|---|---|---|
| Extreme Fear | 14 | 153 | $916 | 355 – 1,979 | 0.78 | $1.06M |
| Fear | 86 | 619 | $628 | 473 – 803 | 0.85 | $2.82M |
| Neutral | 63 | 366 | $443 | 363 – 645 | 0.83 | $1.28M |
| Greed | 197 | 647 | $757 | 572 – 887 | 0.83 | $2.41M |
| Extreme Greed | 112 | 513 | $1,039 | 758 – 1,361 | 0.87 | $2.60M |

Kruskal-Wallis: H = 17.76, p = 0.0014, ε² = 0.006.

Three of the ten pairwise comparisons survive Holm correction, all of them involving
Extreme Greed. Every Cliff's delta comes out negligible except Neutral against Extreme
Greed at −0.174, which is small.

The gap between significance and magnitude is the point. At n = 1,724 you will detect
effects that have no practical use, which is why I have reported ε² and Cliff's delta
next to every p-value. On the continuous index, Spearman ρ = +0.065 (p = 0.007) and
Kendall τ = +0.046. Positive, so performance improves slightly as the index moves toward
greed, which is the reverse of the "be fearful when others are greedy" framing.

Extreme Fear is worth treating with caution. It covers 14 trading days, and its
confidence interval runs from 355 to 1,979. Nothing in this report leans on it.

### 3.2 Behaviour

| Regime | Median trade size | Opens/day | Long bias | Win rate |
|---|---|---|---|---|
| Extreme Fear | $794 | 27.0 | +0.185 | 0.78 |
| Fear | $750 | 16.0 | +0.087 | 0.85 |
| Neutral | $771 | 17.5 | +0.021 | 0.83 |
| Greed | $1,177 | 15.0 | −0.050 | 0.83 |
| Extreme Greed | $1,128 | 17.0 | −0.026 | 0.87 |

Trade size across regimes: p = 0.178, no significant difference. Long bias: p = 0.027,
significant.

This is the part I would take to a desk. The naive hypothesis is that traders get greedy
and size up, and that is not what happens. Position size is flat. What moves is direction
and frequency. These accounts are net long when the index says Extreme Fear and net short
when it says Greed, so they are positioning contrarian to the prevailing mood, and during
Extreme Fear they open roughly 27 positions a day against 15 to 17 elsewhere, spread over
more coins, while posting their worst win rate of the sample at 0.78.

More trades and worse hit rate under panic conditions is a fairly standard overtrading
signature, and it is the one finding here that points at a controllable behaviour rather
than a market property.

### 3.3 Does it survive lagging?

Same-day sentiment is contemporaneous with the price action that generated the PnL, so
using it as an entry signal would be look-ahead bias. Testing previous-day sentiment
against today's PnL:

| Prior-day regime | n | Median PnL | 95% CI |
|---|---|---|---|
| Extreme Fear | 123 | $680 | 374 – 1,584 |
| Fear | 471 | $498 | 330 – 645 |
| Neutral | 267 | $706 | 420 – 1,108 |
| Greed | 462 | $648 | 527 – 822 |
| Extreme Greed | 400 | $1,044 | 843 – 1,378 |

Kruskal-Wallis H = 20.98, p = 0.00032. The association holds when lagged, so it is not
purely an artefact of measuring cause and effect on the same day. The magnitude is still
small.

### 3.4 Trader archetypes

Clustering accounts on behavioural profile, including how far each account's directional
bias swings between Extreme Fear and Extreme Greed. That swing feature is what makes the
segmentation informative — without it you mostly recover a ranking by size and PnL, which
you did not need clustering to find.

| Cluster | n | Description | Opens/day | Long bias | Contrarian swing | Median daily PnL |
|---|---|---|---|---|---|---|
| 0 | 16 | High-frequency contrarians | 57.3 | −0.11 | +0.35 | $2,675 |
| 1 | 13 | Low-frequency trend followers | 8.0 | +0.54 | −0.59 | $935 |
| 2 | 3 | Diversified systematic | 22.0 | −0.36 | +0.68 | $253 |

Cluster 1's negative swing means those accounts lean *more* long as greed rises, so they
are following the mood rather than fading it, and they earn roughly a third of what the
contrarian group earns per day. Cluster 2 is small but distinctive: five coins, 164 active
days, $374 median trade size, so it looks systematic and diversified where the others are
concentrated.

I would not oversell this. Silhouette is 0.215 on 32 accounts, which is weak separation.
An unconstrained k search picked k = 6, but that produced a cluster containing a single
account, which is fitting noise rather than finding structure. I capped k at 4 and
required at least three accounts per cluster. These are descriptive groupings, not
validated segments, and I would want a few hundred accounts before treating them as real.

### 3.5 What predicts a profitable day

Gradient boosting classifier on profitable account-day. The base rate is 86%, so accuracy
is useless as a metric — always predicting "profitable" scores 0.86. Using ROC AUC:
5-fold CV gives 0.627 ± 0.054 and the held-out split gives 0.682.

| Feature | Permutation importance (Δ held-out AUC) |
|---|---|
| closed_notional | 0.080 |
| n_opens | 0.060 |
| med_trade_size | 0.053 |
| fg_value (sentiment) | 0.020 |
| n_coins | 0.018 |
| n_closes | 0.013 |
| long_bias | 0.011 |
| day_of_week | 0.005 |

Importances are computed on the held-out split rather than the training data, because
in-sample importance tells you what the model memorised.

Sentiment ranks fourth, at about a quarter the importance of position notional. That is
probably the single most decision-relevant number in this report: if you want to predict
whether a trader has a good day, how they sized and how often they traded tells you
considerably more than what the market mood was.

An earlier version of this used a regressor scored by R² and returned −0.099, which is
worse than predicting the mean. That was the wrong metric for a binary target rather than
a real result, and the classifier above replaces it.

---

## 4. Recommendations

1. Treat sentiment as a regime filter for sizing, not as an entry signal. At ε² = 0.006 it
   cannot carry a strategy.
2. Neutral is the low-opportunity regime, with the lowest median PnL and the tightest
   dispersion. When the index sits between roughly 40 and 60, either widen entry
   thresholds or trade less.
3. Both tails outperform the middle, which points at volatility rather than sentiment
   direction as the compensated factor. Volatility-scaled sizing is the natural follow-up.
4. Put a frequency cap on Extreme Fear days. Trade count nearly doubles while win rate
   drops to its lowest level in the sample. This is the clearest controllable leak in the
   data.
5. The high-frequency contrarian cluster earns about three times the trend-following
   cluster per day. Their entry logic is where I would spend the next block of research
   time.

---

## 5. Limitations

**Survivorship bias, which is the serious one.** 29 of the 32 accounts are net profitable
and the set totals +$10.3M. This is not a random sample of traders. Accounts that blew up
are plausibly absent, and every conclusion above is conditional on that selection. I would
want to know how this account list was assembled before acting on any of it.

**Autocorrelation.** Sentiment regimes are persistent — Greed covers 197 of 480 days,
often consecutively. Treating account-days as independent observations inflates
significance. A block bootstrap or Newey-West adjustment would be the correct fix, and I
did not have time to implement one, so the p-values here should be read as optimistic.

**Correlation only.** Sentiment and PnL are both downstream of price action. Nothing here
identifies a causal channel.

**Extreme Fear rests on 14 trading days.** The confidence interval reflects that honestly,
but it means the left tail of the U-shape is the weakest part of the finding.

**No leverage data** despite the brief listing it, and **one market cycle** of two mostly
bullish years, so I would not expect these results to transfer to a sustained bear market
without retesting.

---

## 6. Next steps

Funding rates and order book depth as controls, since both plausibly drive the volatility
story better than sentiment does. Out-of-sample validation on a later period. Block
bootstrap for the autocorrelation problem. Holding-period analysis, comparing the regime
at entry against the regime at exit rather than stamping a trade with a single day's
label. And a per-coin breakdown, since BTC sentiment probably means something different
for a BTC position than for an altcoin one.

---

## Reproducing

```bash
python scripts/00_recon.py        # schema checks
python scripts/01_recon_dates.py  # date format and join overlap
python scripts/02_build_clean.py  # clean, join, features
python scripts/03_analysis.py     # hypothesis tests
python scripts/04_charts_ml.py    # clustering, model, charts
```

Seeded at 42 throughout. Deleting `data_processed/`, `outputs/` and `csv_files/` and
re-running reproduces every number in this report.
