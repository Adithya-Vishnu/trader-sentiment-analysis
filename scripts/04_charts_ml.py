"""
Clustering, the predictive model, and all five charts.

The clustering is here because a groupby only shows you the breakdown you asked
for. Whether accounts fall into behavioural groups at all is something you have
to let the data answer.

Writes PNGs to outputs/ and a log to outputs/ml_log.txt.
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance

RAW = Path(r"C:\Users\adith\Desktop\i")
OUT = RAW / "outputs"
CSV = RAW / "csv_files"
OUT.mkdir(exist_ok=True); CSV.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight",
                     "axes.titleweight": "bold", "font.size": 9})
ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
PAL = {"Extreme Fear": "#8B0000", "Fear": "#E07B39", "Neutral": "#9E9E9E",
       "Greed": "#4C9F70", "Extreme Greed": "#1B5E20"}

ad = pd.read_parquet(RAW / "data_processed/account_day.parquet")
tr = pd.read_parquet(RAW / "data_processed/trades_clean.parquet")
ad = ad[ad["sentiment"].notna()].copy()
ad["sentiment"] = pd.Categorical(ad["sentiment"], ORDER, ordered=True)
log = []

# ---- chart 1: the four-panel overview
fig, ax = plt.subplots(2, 2, figsize=(13, 9))

# (a) median PnL + bootstrap CI
rng = np.random.default_rng(42)
meds, los, his = [], [], []
for s in ORDER:
    v = ad.loc[ad["sentiment"] == s, "pnl_net"].dropna().values
    bs = np.median(rng.choice(v, (4000, len(v)), replace=True), axis=1)
    meds.append(np.median(v)); los.append(np.percentile(bs, 2.5)); his.append(np.percentile(bs, 97.5))
err = [np.array(meds)-np.array(los), np.array(his)-np.array(meds)]
ax[0,0].bar(ORDER, meds, yerr=err, capsize=5, color=[PAL[s] for s in ORDER],
            edgecolor="black", linewidth=.6)
ax[0,0].set_title("Median daily PnL by sentiment (95% bootstrap CI)")
ax[0,0].set_ylabel("median net PnL (USD)")
ax[0,0].tick_params(axis="x", rotation=20)

# (b) symlog scale, otherwise the outlier days flatten everything else
data = [ad.loc[ad["sentiment"] == s, "pnl_net"].dropna().values for s in ORDER]
bp = ax[0,1].boxplot(data, labels=ORDER, showfliers=False, patch_artist=True)
for patch, s in zip(bp["boxes"], ORDER):
    patch.set_facecolor(PAL[s]); patch.set_alpha(.75)
ax[0,1].set_yscale("symlog", linthresh=100)
ax[0,1].axhline(0, color="black", lw=.8, ls="--")
ax[0,1].set_title("Daily PnL distribution (symlog; outliers hidden)")
ax[0,1].tick_params(axis="x", rotation=20)

# (c) the directional bias result
lb = ad.groupby("sentiment", observed=True)["long_bias"].mean().reindex(ORDER)
cols = ["#2E7D32" if v > 0 else "#C62828" for v in lb.values]
ax[1,0].bar(ORDER, lb.values, color=cols, edgecolor="black", linewidth=.6)
ax[1,0].axhline(0, color="black", lw=1)
ax[1,0].set_title("Directional bias: long in fear, short in greed  (contrarian)")
ax[1,0].set_ylabel("long bias   (+1 = all long, -1 = all short)")
ax[1,0].tick_params(axis="x", rotation=20)

# (d) activity
act = ad.groupby("sentiment", observed=True)["n_opens"].median().reindex(ORDER)
ax[1,1].bar(ORDER, act.values, color=[PAL[s] for s in ORDER], edgecolor="black", linewidth=.6)
ax[1,1].set_title("Trade frequency spikes in Extreme Fear")
ax[1,1].set_ylabel("median positions opened per account-day")
ax[1,1].tick_params(axis="x", rotation=20)
fig.suptitle("Trader performance & behaviour vs Bitcoin market sentiment",
             fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "01_performance_overview.png"); plt.close(fig)

# ---- chart 2: the evidence for going non-parametric
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
x = ad["pnl_net"].dropna()
ax[0].hist(np.clip(x, -50000, 50000), bins=90, color="#37474F", edgecolor="white", linewidth=.3)
ax[0].set_yscale("log"); ax[0].axvline(0, color="red", ls="--", lw=1)
ax[0].set_title(f"Daily PnL: skew={stats.skew(x):.1f}, kurt={stats.kurtosis(x):.0f}")
ax[0].set_xlabel("net PnL (clipped +/-50k)")
stats.probplot(x, dist="norm", plot=ax[1])
ax[1].set_title("Q-Q vs normal: heavy tails -> t-test invalid")
ax[1].get_lines()[0].set_markersize(2)
ax[2].scatter(ad["fg_value"], np.clip(ad["pnl_net"], -60000, 60000),
              s=6, alpha=.28, c="#1565C0")
rho, p = stats.spearmanr(ad["fg_value"], ad["pnl_net"], nan_policy="omit")
z = np.polyfit(ad["fg_value"], np.clip(ad["pnl_net"], -60000, 60000), 1)
xs = np.linspace(ad["fg_value"].min(), ad["fg_value"].max(), 50)
ax[2].plot(xs, np.polyval(z, xs), color="crimson", lw=1.6)
ax[2].axhline(0, color="black", lw=.7)
ax[2].set_title(f"Fear&Greed index vs PnL\nSpearman rho={rho:+.3f} (p={p:.1e})")
ax[2].set_xlabel("Fear & Greed value (0=extreme fear)"); ax[2].set_ylabel("daily net PnL")
fig.suptitle("Why non-parametric statistics were required", fontweight="bold")
fig.tight_layout(); fig.savefig(OUT / "02_distribution_diagnostics.png"); plt.close(fig)

# ---- clustering accounts into behavioural groups
log.append("=" * 70)
log.append("TRADER ARCHETYPES (KMeans on per-account behavioural profile)")
log.append("=" * 70)

prof = ad.groupby("Account").agg(
    total_pnl=("pnl_net", "sum"),
    med_daily_pnl=("pnl_net", "median"),
    win_rate=("win_rate", "mean"),
    med_size=("med_trade_size", "median"),
    active_days=("date", "nunique"),
    med_opens=("n_opens", "median"),
    long_bias=("long_bias", "mean"),
    coins=("n_coins", "median"),
).dropna()

# How far does each account's positioning swing between the two extremes?
# Without this feature the clustering mostly just recovers a ranking by size
# and PnL, which doesn't need clustering to find.
piv = ad.pivot_table(index="Account", columns="sentiment", values="long_bias",
                     aggfunc="mean", observed=True)
prof["bias_swing"] = piv.get("Extreme Fear", 0).fillna(0) - piv.get("Extreme Greed", 0).fillna(0)
pnl_piv = ad.pivot_table(index="Account", columns="sentiment", values="pnl_net",
                         aggfunc="median", observed=True)
prof["fear_vs_greed_pnl"] = (pnl_piv.get("Extreme Fear", 0).fillna(0)
                             - pnl_piv.get("Extreme Greed", 0).fillna(0))
prof = prof.dropna()

FEATS = ["med_daily_pnl", "win_rate", "med_size", "med_opens",
         "long_bias", "bias_swing", "coins"]
# log1p on heavy-tailed magnitude features so KMeans (Euclidean) isn't dominated
X = prof[FEATS].copy()
for c in ["med_size", "med_opens"]:
    X[c] = np.log1p(X[c])
X["med_daily_pnl"] = np.sign(X["med_daily_pnl"]) * np.log1p(X["med_daily_pnl"].abs())
Xs = StandardScaler().fit_transform(X)

# Only 32 accounts here, so silhouette keeps climbing with k just because
# there are fewer points per cluster. Letting it run unconstrained picked k=6
# with a cluster of one, which is noise rather than an archetype. Capping at 4
# and requiring 3+ accounts per cluster.
log.append("\nk selection by silhouette (capped at k=4, min cluster size 3):")
best_k, best_s = 2, -1
for k in range(2, 5):
    lab = KMeans(k, n_init=25, random_state=42).fit_predict(Xs)
    sizes = np.bincount(lab)
    s = silhouette_score(Xs, lab)
    ok = sizes.min() >= 3
    log.append(f"  k={k}: silhouette={s:.3f}  sizes={sizes.tolist()}"
               f"{'' if ok else '  REJECTED (singleton cluster)'}")
    if ok and s > best_s:
        best_k, best_s = k, s
log.append(f"  -> chose k={best_k} (silhouette={best_s:.3f})")
log.append("  Silhouette around 0.2 is weak separation - these are descriptive")
log.append("  groupings on 32 accounts, not validated segments.")

prof["cluster"] = KMeans(best_k, n_init=25, random_state=42).fit_predict(Xs)
prof_summary = prof.groupby("cluster")[FEATS + ["total_pnl", "active_days"]].median()
prof_summary["n_accounts"] = prof.groupby("cluster").size()
log.append("\ncluster profiles (medians):")
log.append(prof_summary.to_string(float_format=lambda v: f"{v:,.2f}"))
prof.to_csv(CSV / "trader_archetypes.csv")

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
sc = ax[0].scatter(prof["bias_swing"], np.sign(prof["med_daily_pnl"])*np.log1p(prof["med_daily_pnl"].abs()),
                   c=prof["cluster"], s=np.clip(prof["active_days"], 20, 260),
                   cmap="Set1", alpha=.85, edgecolor="black", linewidth=.6)
ax[0].axvline(0, color="grey", ls="--", lw=.8); ax[0].axhline(0, color="grey", ls="--", lw=.8)
ax[0].set_xlabel("contrarian swing  (long bias in Extreme Fear - in Extreme Greed)")
ax[0].set_ylabel("median daily PnL  (signed log)")
ax[0].set_title(f"Trader archetypes (k={best_k}); bubble = active days")
z = prof_summary[FEATS].T
zz = (z - z.mean(axis=1).values.reshape(-1,1)) / z.std(axis=1).values.reshape(-1,1)
sns.heatmap(zz, annot=True, fmt=".1f", cmap="RdBu_r", center=0, ax=ax[1],
            cbar_kws={"label": "z-score vs other clusters"})
ax[1].set_title("What defines each archetype"); ax[1].set_xlabel("cluster")
fig.tight_layout(); fig.savefig(OUT / "03_trader_archetypes.png"); plt.close(fig)

# ---- what predicts a profitable day
log.append("\n" + "=" * 70)
log.append("DRIVER ATTRIBUTION - what predicts a profitable account-day?")
log.append("=" * 70)

m = ad.dropna(subset=["pnl_net", "fg_value"]).copy()
m["dow"] = pd.to_datetime(m["date"]).dt.dayofweek
MF = ["fg_value", "n_opens", "med_trade_size", "long_bias", "n_coins",
      "closed_notional", "n_closes", "dow"]
m = m.dropna(subset=MF)
Xm = m[MF]
# predicting sign rather than magnitude - magnitude is dominated by a handful
# of outlier days and the model would just chase those
ym = (m["pnl_net"] > 0).astype(int)

# Binary target, so classifier and AUC. First pass used a regressor scored by
# R^2 and got -0.099, which was the wrong metric rather than a real result.
# Accuracy is no good either - the base rate is ~86% profitable days, so
# "always profitable" scores 0.86 without learning anything. 0.5 AUC = no skill.
gb = GradientBoostingClassifier(random_state=42, n_estimators=180, max_depth=3)
cvs = cross_val_score(gb, Xm, ym, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                      scoring="roc_auc")
log.append(f"\nbase rate (share of profitable account-days): {ym.mean():.3f}")
log.append(f"5-fold CV ROC AUC: {cvs.mean():.3f} (+/-{cvs.std():.3f})   [0.5 = no skill]")

SKILL = cvs.mean() > 0.60
if SKILL:
    log.append("  -> modest but real discriminative skill, importances below are usable.")
else:
    log.append("  -> little generalisable skill. Treat the importances below as")
    log.append("     in-sample description only, not as drivers.")

# Importance on a held-out split, not the training data - in-sample importance
# just tells you what the model memorised.
Xtr, Xte, ytr, yte = train_test_split(Xm, ym, test_size=0.3, random_state=42, stratify=ym)
gb.fit(Xtr, ytr)
pi = permutation_importance(gb, Xte, yte, n_repeats=12, random_state=42, scoring="roc_auc")
imp = pd.DataFrame({"feature": MF, "importance": pi.importances_mean,
                    "std": pi.importances_std}).sort_values("importance", ascending=False)
log.append(f"\nheld-out test AUC: {roc_auc_score(yte, gb.predict_proba(Xte)[:,1]):.3f}")
log.append("permutation importance (drop in held-out AUC when feature is shuffled):")
log.append(imp.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
imp.to_csv(CSV / "feature_importance.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(imp["feature"][::-1], imp["importance"][::-1], xerr=imp["std"][::-1],
        color="#455A64", edgecolor="black", linewidth=.5)
ax.set_title(f"Predictors of a profitable day  (CV AUC={cvs.mean():.2f}"
             f"{' - weak, in-sample only' if not SKILL else ''})")
ax.set_xlabel("permutation importance (drop in held-out AUC)")
fig.tight_layout(); fig.savefig(OUT / "04_feature_importance.png"); plt.close(fig)

# ---- chart 5: regime and PnL over time
fig, ax = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True,
                       gridspec_kw={"height_ratios": [1, 2]})
daily = ad.groupby("date").agg(pnl=("pnl_net", "sum"), fg=("fg_value", "first")).reset_index()
daily["date"] = pd.to_datetime(daily["date"])
daily = daily.sort_values("date")
ax[0].fill_between(daily["date"], daily["fg"], 50, where=daily["fg"] >= 50,
                   color="#2E7D32", alpha=.5, interpolate=True, label="greed")
ax[0].fill_between(daily["date"], daily["fg"], 50, where=daily["fg"] < 50,
                   color="#C62828", alpha=.5, interpolate=True, label="fear")
ax[0].axhline(50, color="black", lw=.8)
ax[0].set_ylabel("F&G index"); ax[0].legend(loc="upper left", fontsize=8)
ax[0].set_title("Sentiment regime vs aggregate daily PnL", fontweight="bold")
ax[1].bar(daily["date"], daily["pnl"],
          color=np.where(daily["pnl"] >= 0, "#2E7D32", "#C62828"), width=1.4)
ax[1].axhline(0, color="black", lw=.8)
ax[1].set_yscale("symlog", linthresh=1000)
ax[1].set_ylabel("total daily net PnL (symlog)"); ax[1].set_xlabel("date")
fig.tight_layout(); fig.savefig(OUT / "05_timeline.png"); plt.close(fig)

(OUT / "ml_log.txt").write_text("\n".join(log), encoding="utf-8")
print("\n".join(log))
print(f"\n[saved] 5 charts -> {OUT}")
