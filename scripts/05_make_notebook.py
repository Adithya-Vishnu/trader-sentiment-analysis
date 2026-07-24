"""Builds the walkthrough notebook. Run 02_build_clean.py first."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
c = []


def md(s):
    c.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    c.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Trader performance vs Bitcoin market sentiment

Primetrade.ai data science assignment.

211,224 Hyperliquid fills across 32 accounts and 246 coins, May 2023 to May 2025,
joined against the daily Bitcoin Fear & Greed Index.

The question is how trader performance relates to market sentiment, what patterns sit
underneath that, and whether any of it is usable. I've kept the data quality section
first because two of the four problems I found would have quietly produced wrong answers
rather than errors, and the parsing choices later in the notebook only make sense once
you've seen them.
""")

code("""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from pathlib import Path

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
pd.set_option("display.width", 180, "display.max_columns", 40)

ROOT = Path.cwd()
ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
rng = np.random.default_rng(42)
""")

md("""
## 1. Data quality

Four problems. I'm reproducing the evidence for each rather than just asserting it,
since a couple of them are the kind of thing you'd reasonably want to check yourself.
""")

code("""
raw = pd.read_csv(ROOT / "historical_data.csv")
print(f"rows: {len(raw):,}   accounts: {raw['Account'].nunique()}   coins: {raw['Coin'].nunique()}")

# the epoch timestamp column doesn't survive inspection
print(f"\\nunique `Timestamp` values : {raw['Timestamp'].nunique()}  across {len(raw):,} rows")
print(f"unique `Trade ID` values  : {raw['Trade ID'].nunique():,}")
print("sample:", raw['Timestamp'].head(3).tolist())
""")

md("""
Seven distinct values across 211,224 rows. Excel wrote the epoch in scientific notation
on export and rounded it to three significant figures, so the column is gone. `Trade ID`
went the same way. `Timestamp IST` survived because it's a formatted string, so that's
what I use.
""")

code("""
# which way round is the date? worth checking rather than assuming
f1 = raw["Timestamp IST"].str.split("-").str[0].astype(int)
print(f"field-1 max = {f1.max()}  -> day-first")

wrong = pd.to_datetime(raw["Timestamp IST"], dayfirst=False, errors="coerce")
right = pd.to_datetime(raw["Timestamp IST"], format="%d-%m-%Y %H:%M")
print(f"rows parsed to a different date if you let pandas infer: {(wrong != right).sum():,}"
      f" ({(wrong != right).mean():.1%})")
""")

md("""
The day field reaches 31, so the format is DD-MM-YYYY. Pandas defaults to month-first
whenever both fields are 12 or under, which silently moves about 40% of the file onto the
wrong date and therefore onto the wrong day's sentiment. No warning is raised. I pass an
explicit format string so a malformed row throws instead.

The third issue doesn't show up in a single cell: the Fear & Greed index is stamped at
00:00 UTC while trades are in IST. Anything traded between midnight and 05:30 IST gets
attributed to the previous day's regime unless you convert first. The pipeline localises
to Asia/Kolkata, converts to UTC, and joins on the UTC date.
""")

code("""
# half the PnL column is zero - worth understanding why before averaging anything
print("Closed PnL == 0 :", f"{(raw['Closed PnL']==0).mean():.1%} of rows")
print()
print(raw.groupby("Direction")["Closed PnL"]
        .agg(n="size", nonzero=lambda s: (s != 0).sum(), total="sum")
        .sort_values("nonzero", ascending=False).head(8))
""")

md("""
PnL realises on the fill that closes a position, not the one that opens it, so opening
fills carry a structural zero. Averaging across every row mixes real outcomes with those
zeros.

My first version of the fix treated only perp closes, flips and forced events as
realising. The build audit then flagged 19,646 rows that weren't marked realised but had
non-zero PnL, all of them spot `Sell` — $2.9M, around 28% of total PnL, which I'd have
thrown away. Spot sells close exposure just like perp closes do. The rule is now written
around whether a fill closes exposure rather than whether it's a perp, and the audit
confirms it captures 100% of the $10.3M in the file.

The cleaned tables below come out of `scripts/02_build_clean.py`.
""")

code("""
ad = pd.read_parquet(ROOT / "data_processed/account_day.parquet")
ad = ad[ad["sentiment"].notna()].copy()
ad["sentiment"] = pd.Categorical(ad["sentiment"], ORDER, ordered=True)
print(f"account-days: {len(ad):,}")
ad.head(3)
""")

md("""
## 2. Choosing the tests

Which tests are valid here isn't a matter of preference. If PnL isn't anywhere near
normal, a t-test will hand back a confident number that means nothing.
""")

code("""
x = ad["pnl_net"].dropna()
sh = stats.shapiro(x.sample(min(4999, len(x)), random_state=42))   # W is unreliable above ~5k
print(f"n            : {len(x):,}")
print(f"mean         : {x.mean():>12,.0f}")
print(f"median       : {x.median():>12,.0f}   <- mean is {x.mean()/x.median():.1f}x this")
print(f"skewness     : {stats.skew(x):>12,.2f}")
print(f"excess kurt. : {stats.kurtosis(x):>12,.1f}")
print(f"Shapiro-Wilk : W={sh.statistic:.4f}, p={sh.pvalue:.2e}")
""")

code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].hist(np.clip(x, -50000, 50000), bins=80, color="#37474F")
ax[0].set_yscale("log"); ax[0].axvline(0, color="red", ls="--")
ax[0].set_title("Daily PnL, log count")
stats.probplot(x, dist="norm", plot=ax[1])
ax[1].get_lines()[0].set_markersize(2)
ax[1].set_title("Q-Q against normal")
plt.tight_layout(); plt.show()
""")

md("""
Skewness 6.48, excess kurtosis 95, and the Q-Q plot departs from the line at both ends.
So: Kruskal-Wallis and Mann-Whitney rather than ANOVA and t-tests, medians rather than
means, bootstrap intervals rather than normal-approximation ones, and Spearman rather
than Pearson.

I also aggregate to account-day rather than working per trade. One account is 19% of all
fills and the top eight are about 68%, so per-trade tests would substantially be
measuring one trader's habits.
""")

md("""
## 3. Performance by regime
""")

code("""
def boot_ci(v, n=5000):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    b = np.median(rng.choice(v, (n, len(v)), replace=True), axis=1)
    return np.median(v), np.percentile(b, 2.5), np.percentile(b, 97.5)

rows = []
for s in ORDER:
    g = ad[ad["sentiment"] == s]
    med, lo, hi = boot_ci(g["pnl_net"])
    rows.append(dict(regime=s, trading_days=g["date"].nunique(), account_days=len(g),
                     median_pnl=med, ci_lo=lo, ci_hi=hi,
                     win_rate=g["win_rate"].mean(), total_pnl=g["pnl_net"].sum()))
pd.DataFrame(rows).round(2)
""")

code("""
groups = [ad.loc[ad["sentiment"] == s, "pnl_net"].dropna().values for s in ORDER]
H, p = stats.kruskal(*groups)
eps2 = (H - len(ORDER) + 1) / (len(ad) - len(ORDER))
print(f"Kruskal-Wallis H = {H:.2f},  p = {p:.2e}")
print(f"epsilon^2        = {eps2:.4f}   ({eps2:.1%} of variance)")
""")

md("""
Significant, and small. Those two facts sit together uncomfortably but both are true: the
regimes genuinely differ, and sentiment accounts for around 0.6% of the variance in daily
PnL. At n = 1,724 you will pick up effects far too small to act on, which is why I've put
an effect size next to every p-value in this notebook.

The shape is worth noting too. Median PnL is U-shaped — Extreme Greed highest at $1,039,
Extreme Fear second at $916, and Neutral lowest at $443. If the direction of sentiment
were what mattered you wouldn't expect both tails to beat the middle. Volatility looks
like the better explanation.
""")

code("""
def cliffs(a, b):
    n1, n2 = len(a), len(b)
    r = stats.rankdata(np.concatenate([a, b]))
    return 2*(r[:n1].sum() - n1*(n1+1)/2)/(n1*n2) - 1

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); prev = 0.0
    for i, idx in enumerate(o):
        prev = max(prev, (m-i)*p[idx]); adj[idx] = min(prev, 1.0)
    return adj

recs, praw = [], []
for i in range(5):
    for j in range(i+1, 5):
        _, pp = stats.mannwhitneyu(groups[i], groups[j], alternative="two-sided")
        recs.append(dict(a=ORDER[i], b=ORDER[j], cliffs_delta=cliffs(groups[i], groups[j])))
        praw.append(pp)
pw = pd.DataFrame(recs); pw["p_raw"] = praw; pw["p_holm"] = holm(praw)
pw["significant"] = pw["p_holm"] < .05
pw.sort_values("p_holm").round(4)
""")

md("""
Ten pairwise comparisons, so Holm correction. Three survive, all involving Extreme Greed,
and every Cliff's delta comes out negligible bar Neutral against Extreme Greed at -0.174.
""")

code("""
rho, prho = stats.spearmanr(ad["fg_value"], ad["pnl_net"], nan_policy="omit")
print(f"Spearman rho = {rho:+.4f}  (p = {prho:.2e})")
""")

md("""
Positive, so performance drifts up slightly as the index moves toward greed. That's the
reverse of the usual "be fearful when others are greedy" framing, at least for this set
of accounts.

One caveat before moving on: Extreme Fear covers 14 trading days and its interval runs
from 355 to 1,979. Nothing here should lean on it.
""")

md("""
## 4. What traders actually do

Performance is the outcome. Behaviour is the decision, and it turned out to be the more
interesting half.
""")

code("""
beh = ad.groupby("sentiment", observed=True).agg(
    med_trade_size=("med_trade_size", "median"),
    opens_per_day=("n_opens", "median"),
    long_bias=("long_bias", "mean"),
    win_rate=("win_rate", "mean"),
).reindex(ORDER)
display(beh.round(3))

for col, name in [("med_trade_size", "trade size"), ("long_bias", "long bias")]:
    g = [ad.loc[ad["sentiment"] == s, col].dropna().values for s in ORDER]
    H2, p2 = stats.kruskal(*g)
    print(f"{name:12s}: H={H2:5.2f}  p={p2:.4f}")
""")

md("""
The obvious hypothesis is that traders get greedy and size up. That isn't what happens.
Trade size doesn't differ significantly across regimes (p = 0.178). What moves is
direction (p = 0.027) and frequency.

These accounts are net long when the index reads Extreme Fear (+0.185) and net short
under Greed (-0.050), so they position against the prevailing mood. And during Extreme
Fear they open around 27 positions a day against 15 to 17 elsewhere, across more coins,
while posting their worst win rate in the sample at 0.78.

More trades and a worse hit rate under stress is a fairly standard overtrading
signature. It's also the only finding here that points at something a desk could
actually control.
""")

md("""
## 5. Does it survive lagging?

Same-day sentiment is measured over the same price action that produced the PnL, so
using it as an entry signal would be look-ahead. The honest version tests yesterday's
regime against today's outcome.
""")

code("""
tr = pd.read_parquet(ROOT / "data_processed/trades_clean.parquet")
lag = (tr[tr["realised"] & tr["sentiment_prev"].notna()]
       .groupby(["Account", "date", "sentiment_prev"], observed=True)["pnl_net"]
       .sum().reset_index())
rows = []
for s in ORDER:
    g = lag.loc[lag["sentiment_prev"] == s, "pnl_net"]
    med, lo, hi = boot_ci(g)
    rows.append(dict(prev_day=s, n=len(g), median_pnl=med, ci_lo=lo, ci_hi=hi))
display(pd.DataFrame(rows).round(0))

lg = [lag.loc[lag["sentiment_prev"] == s, "pnl_net"].dropna().values for s in ORDER]
H3, p3 = stats.kruskal(*lg)
print(f"Kruskal-Wallis H={H3:.2f}, p={p3:.2e}")
""")

md("""
It holds at p = 0.0003, so the association isn't purely an artefact of measuring cause
and effect on the same day. The magnitude is still small.
""")

md("""
## 6. Do the accounts group into types?

A groupby only shows the breakdown you asked for. Whether these accounts fall into
behavioural groups at all is something the data has to answer, so I clustered them on
behavioural profile — including how far each account's positioning swings between the two
sentiment extremes. That swing feature is what makes the result interesting; without it
you mostly recover a ranking by size and PnL, which didn't need clustering.
""")

code("""
arch = pd.read_csv(ROOT / "csv_files/trader_archetypes.csv", index_col=0)
prof = arch.groupby("cluster")[["med_daily_pnl", "win_rate", "med_size", "med_opens",
                                "long_bias", "bias_swing", "coins", "active_days"]].median()
prof["n_accounts"] = arch.groupby("cluster").size()
prof.round(2)
""")

md("""
Three groups. Cluster 0 (16 accounts) trades heavily — 57 opens a day — with a positive
contrarian swing, and earns a median $2,675 a day. Cluster 1 (13 accounts) trades 8 times
a day with a *negative* swing, meaning they lean further long as greed rises, so they're
following the mood rather than fading it, and they earn about a third as much. Cluster 2
is only 3 accounts but distinctive: five coins, 164 active days, $374 median trade size,
so it reads as systematic and diversified where the others are concentrated.

I wouldn't push this too hard. Silhouette is 0.215 on 32 accounts, which is weak. Letting
the k search run unconstrained picked k=6 and produced a cluster containing one account,
which is fitting noise, so I capped k at 4 and required at least three accounts per
cluster. These are descriptive groupings, not validated segments.
""")

md("""
## 7. What predicts a profitable day

Base rate is 86% profitable account-days, so accuracy is useless as a metric — always
predicting "profitable" scores 0.86 without learning anything. Using ROC AUC instead, and
computing importance on a held-out split rather than the training data.
""")

code("""
imp = pd.read_csv(ROOT / "csv_files/feature_importance.csv")
display(imp.round(4))
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.barh(imp["feature"][::-1], imp["importance"][::-1], color="#455A64")
ax.set_xlabel("drop in held-out AUC when shuffled")
ax.set_title("CV AUC 0.627 +/- 0.054, held-out 0.682")
plt.tight_layout(); plt.show()
""")

md("""
Sentiment comes fourth, at roughly a quarter the importance of position notional. That's
probably the most decision-relevant number in the whole analysis: if you want to know
whether a trader had a good day, how they sized and how often they traded tells you
considerably more than what the market mood was.

For the record, an earlier pass used a regressor scored by R² and returned -0.099. That
was the wrong metric for a binary target rather than a real finding, and the classifier
above replaces it.
""")

md("""
## 8. Where that leaves things

Sentiment relates to performance but explains very little of it, so it belongs in a
sizing or regime-filter role rather than as an entry signal. Neutral is the weakest
regime to be trading. Both tails beat the middle, which points at volatility rather than
sentiment direction as the compensated factor. And the behavioural results — contrarian
positioning, and a near-doubling of trade frequency under Extreme Fear at the worst win
rate in the sample — are more actionable than anything in the performance numbers.

What I'd want before acting on any of it:

The account set is 29 profitable out of 32, totalling +$10.3M. That's not a random sample
of traders, and I'd want to know how the list was assembled, because survivorship bias
plausibly drives a chunk of what's above.

Regimes are highly persistent — Greed covers 197 of 480 days, often consecutively — so
treating account-days as independent inflates significance. A block bootstrap would fix
it and I didn't have time to implement one, so read the p-values as optimistic.

Beyond that: no leverage column despite the brief listing one, Extreme Fear rests on 14
days, and the sample covers a single mostly bullish cycle. Funding rates and order book
depth are the first things I'd add, since both plausibly explain the volatility story
better than sentiment does.
""")

nb["cells"] = c
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python",
                             "name": "python3"},
               "language_info": {"name": "python", "version": "3.13.3"}}
p = Path(r"C:\Users\adith\Desktop\i") / "trader_sentiment_analysis.ipynb"
nbf.write(nb, str(p))
print("wrote", p, f"({len(c)} cells)")
