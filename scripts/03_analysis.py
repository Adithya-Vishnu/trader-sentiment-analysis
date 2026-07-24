"""
Hypothesis tests on the account-day table.

Working at account-day rather than per trade because one account is 19% of all
fills - per-trade tests would mostly be measuring that one trader.

Everything gets an effect size alongside the p-value. At n=1,724 you will find
significance in effects too small to act on, so p-values alone are misleading
here.

Writes result tables to csv_files/ and a full log to outputs/analysis_log.txt.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

RAW = Path(r"C:\Users\adith\Desktop\i")
OUT = RAW / "outputs"
CSV = RAW / "csv_files"
OUT.mkdir(exist_ok=True)
CSV.mkdir(exist_ok=True)

rng = np.random.default_rng(42)          # seeded: results must be reproducible
ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]

ad = pd.read_parquet(RAW / "data_processed/account_day.parquet")
tr = pd.read_parquet(RAW / "data_processed/trades_clean.parquet")
ad = ad[ad["sentiment"].notna()].copy()

lines = []
def say(s=""):
    print(s)
    lines.append(str(s))


# --------------------------------------------------------------- helpers
def boot_median_ci(x, n=5000, alpha=0.05):
    """Percentile bootstrap CI for a median - the normal-approximation CI
    doesn't hold on tails this heavy."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 3:
        return np.nan, np.nan, np.nan
    meds = np.median(rng.choice(x, (n, len(x)), replace=True), axis=1)
    return np.median(x), np.percentile(meds, 100*alpha/2), np.percentile(meds, 100*(1-alpha/2))


def cliffs_delta(a, b):
    """Effect size in -1..+1 that doesn't assume a distribution shape, so it
    works here where Cohen's d wouldn't. Romano thresholds: <.147 negligible,
    <.33 small, <.474 medium, above that large."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    # rank-based formulation: O(n log n) instead of O(n*m) pairwise
    n1, n2 = len(a), len(b)
    ranks = stats.rankdata(np.concatenate([a, b]))
    r1 = ranks[:n1].sum()
    u1 = r1 - n1*(n1+1)/2
    return 2*u1/(n1*n2) - 1


def mag(d):
    d = abs(d)
    return ("negligible" if d < .147 else "small" if d < .33
            else "medium" if d < .474 else "large")


def holm(pvals):
    """Holm-Bonferroni step-down. Same family-wise error control as plain
    Bonferroni but less conservative."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    prev = 0.0
    for i, idx in enumerate(order):
        val = (m - i) * p[idx]
        prev = max(prev, val)
        adj[idx] = min(prev, 1.0)
    return adj


say("=" * 74)
say("SECTION 0 - IS THE DATA NORMAL?  (justifies every test choice that follows)")
say("=" * 74)
x = ad["pnl_net"].dropna()
say(f"n account-days          : {len(x):,}")
say(f"mean daily PnL          : {x.mean():>12,.2f}")
say(f"median daily PnL        : {x.median():>12,.2f}")
say(f"std dev                 : {x.std():>12,.2f}")
say(f"skewness                : {stats.skew(x):>12,.2f}   (0 = symmetric)")
say(f"excess kurtosis         : {stats.kurtosis(x):>12,.2f}   (0 = normal tails)")
sh = stats.shapiro(x.sample(min(4999, len(x)), random_state=42))
say(f"Shapiro-Wilk W={sh.statistic:.4f}, p={sh.pvalue:.3e}")
say(f"  -> mean is {x.mean()/x.median():.1f}x the median. Normality isn't close.")
say("     Everything below uses Kruskal-Wallis / Mann-Whitney, medians and")
say("     bootstrap CIs. A t-test would not be valid on this.")

say()
say("=" * 74)
say("SECTION 1 - DOES PERFORMANCE DIFFER BY SENTIMENT REGIME?")
say("=" * 74)
rows = []
for s in ORDER:
    g = ad[ad["sentiment"] == s]
    med, lo, hi = boot_median_ci(g["pnl_net"])
    rows.append(dict(sentiment=s, account_days=len(g), trading_days=g["date"].nunique(),
                     total_pnl=g["pnl_net"].sum(), mean_pnl=g["pnl_net"].mean(),
                     median_pnl=med, ci_lo=lo, ci_hi=hi,
                     win_rate=g["win_rate"].mean(),
                     med_trade_size=g["med_trade_size"].median(),
                     long_bias=g["long_bias"].mean()))
summary = pd.DataFrame(rows)
say(summary.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
summary.to_csv(CSV / "performance_by_sentiment.csv", index=False)

groups = [ad.loc[ad["sentiment"] == s, "pnl_net"].dropna().values for s in ORDER]
H, p = stats.kruskal(*groups)
eps2 = (H - len(ORDER) + 1) / (len(ad) - len(ORDER))
say()
say(f"Kruskal-Wallis H = {H:.3f}, p = {p:.3e}, epsilon^2 = {eps2:.4f}")
say(f"  -> {'REJECT' if p < .05 else 'CANNOT REJECT'} H0 that all 5 regimes share a distribution.")

say()
say("Pairwise Mann-Whitney U (Holm-corrected for 10 comparisons):")
pairs, praw = [], []
for i in range(len(ORDER)):
    for j in range(i+1, len(ORDER)):
        a, b = groups[i], groups[j]
        u, pp = stats.mannwhitneyu(a, b, alternative="two-sided")
        pairs.append((ORDER[i], ORDER[j], cliffs_delta(a, b)))
        praw.append(pp)
padj = holm(praw)
pw = pd.DataFrame([dict(group_a=a, group_b=b, cliffs_delta=d, magnitude=mag(d),
                        p_raw=pr, p_holm=pa, significant=pa < .05)
                   for (a, b, d), pr, pa in zip(pairs, praw, padj)])
say(pw.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
pw.to_csv(CSV / "pairwise_tests.csv", index=False)

say()
say("=" * 74)
say("SECTION 2 - CONTINUOUS VIEW (uses the 0-100 index, not just the label)")
say("=" * 74)
d = ad.dropna(subset=["fg_value", "pnl_net"])
rho, prho = stats.spearmanr(d["fg_value"], d["pnl_net"])
tau, ptau = stats.kendalltau(d["fg_value"], d["pnl_net"])
say(f"Spearman rho = {rho:+.4f}  p = {prho:.3e}")
say(f"Kendall  tau = {tau:+.4f}  p = {ptau:.3e}")
say("  (Rank correlations rather than Pearson - no reason to assume the")
say("   relationship is linear, and Pearson doesn't survive tails like these.)")

say()
say("=" * 74)
say("SECTION 3 - BEHAVIOUR: WHAT DO TRADERS *DO* IN EACH REGIME?")
say("=" * 74)
beh = ad.groupby("sentiment", observed=True).agg(
    med_trade_size_usd=("med_trade_size", "median"),
    med_opens_per_day=("n_opens", "median"),
    mean_long_bias=("long_bias", "mean"),
    med_coins=("n_coins", "median"),
).reindex(ORDER)
say(beh.to_string(float_format=lambda v: f"{v:,.3f}"))
beh.to_csv(CSV / "behaviour_by_sentiment.csv")

for col, label in [("med_trade_size", "trade size"), ("long_bias", "long bias")]:
    gs = [ad.loc[ad["sentiment"] == s, col].dropna().values for s in ORDER]
    H2, p2 = stats.kruskal(*gs)
    say(f"\nKruskal-Wallis on {label}: H={H2:.2f}, p={p2:.3e} "
        f"-> {'differs' if p2 < .05 else 'no difference'} across regimes")

say()
say("=" * 74)
say("SECTION 4 - IS IT ACTIONABLE?  (yesterday's sentiment -> today's PnL)")
say("=" * 74)
say("Same-day sentiment is measured over the same price action that generated")
say("the PnL, so trading on it would be look-ahead. Testing yesterday's regime")
say("against today's outcome instead.")
tl = tr[tr["realised"] & tr["sentiment_prev"].notna()]
lag = tl.groupby(["Account", "date", "sentiment_prev"], observed=True)["pnl_net"] \
        .sum().reset_index()
rows = []
for s in ORDER:
    g = lag.loc[lag["sentiment_prev"] == s, "pnl_net"]
    med, lo, hi = boot_median_ci(g)
    rows.append(dict(prev_day_sentiment=s, n=len(g), median_pnl=med,
                     ci_lo=lo, ci_hi=hi, mean_pnl=g.mean()))
lagdf = pd.DataFrame(rows)
say(lagdf.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
lagdf.to_csv(CSV / "lagged_sentiment.csv", index=False)
lg = [lag.loc[lag["sentiment_prev"] == s, "pnl_net"].dropna().values for s in ORDER]
H3, p3 = stats.kruskal(*lg)
say(f"\nKruskal-Wallis on lagged signal: H={H3:.2f}, p={p3:.3e}")
say(f"  -> lagged sentiment {'IS' if p3 < .05 else 'is NOT'} associated with next-day PnL")

Path(OUT / "analysis_log.txt").write_text("\n".join(lines), encoding="utf-8")
say(f"\n[saved] {OUT/'analysis_log.txt'} and 4 CSVs in {CSV}")
