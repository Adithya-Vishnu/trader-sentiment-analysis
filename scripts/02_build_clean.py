"""
Clean the raw fills, join sentiment, build the aggregate tables.

Outputs three tables at different grains:
    trades_clean.parquet     one row per fill
    account_day.parquet      one row per account-day  <- main analysis table
    account_regime.parquet   one row per account-regime

Run 00_recon.py and 01_recon_dates.py first if you want to see the evidence
behind the parsing choices below.
"""
import numpy as np
import pandas as pd
from pathlib import Path

RAW = Path(r"C:\Users\adith\Desktop\i")
OUT = RAW / "data_processed"
OUT.mkdir(exist_ok=True)

tr = pd.read_csv(RAW / "historical_data.csv")
fg = pd.read_csv(RAW / "fear_greed_index.csv")

# --------------------------------------------------------------------- clean

# Timestamp and Trade ID are junk - exported in scientific notation, so the
# epoch got rounded to 3 sig figs. 7 unique Timestamp values across 211k rows.
# Timestamp IST survived because it's a formatted string.
tr = tr.drop(columns=["Timestamp", "Trade ID"])

# Explicit format, NOT dayfirst=True and not inference. The file is DD-MM-YYYY
# (day field reaches 31) and pandas defaults to month-first on anything
# ambiguous, which silently swaps ~40% of rows onto the wrong date.
tr["dt_ist"] = pd.to_datetime(tr["Timestamp IST"], format="%d-%m-%Y %H:%M")

# F&G is published 00:00 UTC, trades are IST (+5:30). Without this conversion
# everything traded between midnight and 05:30 IST gets the previous day's
# regime.
tr["dt_utc"] = (tr["dt_ist"]
                .dt.tz_localize("Asia/Kolkata", ambiguous="NaT", nonexistent="NaT")
                .dt.tz_convert("UTC"))
tr["date"] = tr["dt_utc"].dt.date

# Direction has 12 distinct values, not the 4 you'd expect. Bucket them so we
# can filter on economic role rather than string matching all over the place.
OPENING = {"Open Long", "Open Short"}
CLOSING = {"Close Long", "Close Short"}
FLIP = {"Short > Long", "Long > Short"}          # closes one side, opens the other
SPOT = {"Buy", "Sell", "Spot Dust Conversion"}
FORCED = {"Auto-Deleveraging", "Liquidated Isolated Short", "Settlement"}


def role(d):
    if d in OPENING:
        return "open"
    if d in CLOSING:
        return "close"
    if d in FLIP:
        return "flip"
    if d in SPOT:
        return "spot"
    if d in FORCED:
        return "forced"
    return "other"


tr["role"] = tr["Direction"].map(role)
tr["is_perp"] = tr["role"].isin(["open", "close", "flip", "forced"])

# The important one. PnL lands on the fill that CLOSES exposure - opening fills
# carry Closed PnL = 0 by construction, which is 50.6% of the file. Averaging
# across all rows mixes real outcomes with structural zeros.
#
# First cut of this was perp-only (close/flip/forced) and the audit at the
# bottom caught 19,646 rows it was missing: spot Sell realises too, $2.9M or
# 28% of total PnL. So the test has to be "does this close exposure", not
# "is this a perp". Spot Buy and Dust Conversion never realise - checked.
tr["realised"] = (tr["role"].isin(["close", "flip", "forced"])
                  | (tr["Direction"] == "Sell"))

# mirror of the above: fills where the trader actually made a sizing decision
tr["is_opening"] = (tr["role"] == "open") | (tr["Direction"] == "Buy")

tr["position_side"] = np.select(
    [tr["Direction"].isin(["Open Long", "Close Long", "Short > Long"]),
     tr["Direction"].isin(["Open Short", "Close Short", "Long > Short",
                           "Liquidated Isolated Short"])],
    ["long", "short"], default="none")

# There's no leverage column in the file despite the brief mentioning one.
# This is the closest honest proxy - trade notional against exposure already
# open - but it is NOT account leverage, we have no margin or equity data.
tr["notional_usd"] = tr["Size USD"]
tr["start_notional"] = tr["Start Position"].abs() * tr["Execution Price"]
tr["size_vs_position"] = np.where(
    tr["start_notional"] > 0, tr["notional_usd"] / tr["start_notional"], np.nan)

# normalise PnL so a $100 trade is comparable to a $1M one
tr["pnl_pct_notional"] = np.where(
    tr["notional_usd"] > 0, tr["Closed PnL"] / tr["notional_usd"], np.nan)
tr["fee_pct_notional"] = np.where(
    tr["notional_usd"] > 0, tr["Fee"] / tr["notional_usd"], np.nan)

# Closed PnL is gross of the fee on that fill
tr["pnl_net"] = tr["Closed PnL"] - tr["Fee"]

# ---------------------------------------------------------------------- join
fg["date"] = pd.to_datetime(fg["date"]).dt.date
fg = fg.rename(columns={"value": "fg_value", "classification": "sentiment"})
fg = fg[["date", "fg_value", "sentiment"]].drop_duplicates("date")

# left join keeps unmatched days visible as NaN instead of silently dropping
# them. Only 1 trade-day lacks sentiment before the UTC shift, 0 after.
df = tr.merge(fg, on="date", how="left")
assert len(df) == len(tr), "row count changed - duplicate dates in sentiment file"

SENT_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
df["sentiment"] = pd.Categorical(df["sentiment"], categories=SENT_ORDER, ordered=True)

# Lagged sentiment. Same-day sentiment is measured over the same price action
# that produced the PnL, so it can't be used as a signal without look-ahead.
# Shifting the sentiment dates forward a day gives us yesterday's regime
# against today's outcome.
fg_lag = fg.sort_values("date").copy()
fg_lag["date"] = fg_lag["date"] + pd.Timedelta(days=1)
fg_lag = fg_lag.rename(columns={"fg_value": "fg_value_prev",
                                "sentiment": "sentiment_prev"})
df = df.merge(fg_lag, on="date", how="left")
df["sentiment_prev"] = pd.Categorical(df["sentiment_prev"],
                                      categories=SENT_ORDER, ordered=True)
df["fg_delta"] = df["fg_value"] - df["fg_value_prev"]

df.to_parquet(OUT / "trades_clean.parquet", index=False)

# ----------------------------------------------------------- account x day
# Two views: performance comes from realising fills, behaviour from opening
# fills. Mixing them is how you end up measuring nothing.
r = df[df["realised"]]
o = df[df["is_opening"]]

perf = r.groupby(["Account", "date"]).agg(
    pnl_net=("pnl_net", "sum"),
    pnl_gross=("Closed PnL", "sum"),
    n_closes=("Closed PnL", "size"),
    wins=("Closed PnL", lambda s: (s > 0).sum()),
    closed_notional=("notional_usd", "sum"),
    med_pnl_pct=("pnl_pct_notional", "median"),
)
beh = o.groupby(["Account", "date"]).agg(
    n_opens=("notional_usd", "size"),
    opened_notional=("notional_usd", "sum"),
    med_trade_size=("notional_usd", "median"),
    long_opens=("position_side", lambda s: (s == "long").sum()),
    short_opens=("position_side", lambda s: (s == "short").sum()),
    n_coins=("Coin", "nunique"),
)
ad = perf.join(beh, how="outer").reset_index()
ad = ad.merge(fg, on="date", how="left")
ad["sentiment"] = pd.Categorical(ad["sentiment"], categories=SENT_ORDER, ordered=True)

ad["win_rate"] = ad["wins"] / ad["n_closes"]
ad["roi_on_closed"] = ad["pnl_net"] / ad["closed_notional"].replace(0, np.nan)

# +1 = opened only longs that day, -1 = only shorts, 0 = balanced
tot_opens = ad["long_opens"] + ad["short_opens"]
ad["long_bias"] = (ad["long_opens"] - ad["short_opens"]) / tot_opens.replace(0, np.nan)
ad.to_parquet(OUT / "account_day.parquet", index=False)

# -------------------------------------------------------- account x regime
ar = ad.groupby(["Account", "sentiment"], observed=True).agg(
    days=("date", "nunique"),
    pnl_net=("pnl_net", "sum"),
    med_daily_pnl=("pnl_net", "median"),
    mean_daily_pnl=("pnl_net", "mean"),
    std_daily_pnl=("pnl_net", "std"),
    win_rate=("win_rate", "mean"),
    med_trade_size=("med_trade_size", "median"),
    long_bias=("long_bias", "mean"),
    total_notional=("opened_notional", "sum"),
).reset_index()
ar.to_parquet(OUT / "account_regime.parquet", index=False)

# --------------------------------------------------------------------- audit
# These checks are the reason the spot-Sell bug got caught. Keep them.
print("=" * 68)
print("BUILD AUDIT")
print("=" * 68)
print(f"trades in           : {len(tr):,}")
print(f"trades out          : {len(df):,}   (must match)")
print(f"unmatched sentiment : {df['sentiment'].isna().sum()} rows")
print(f"\nrole breakdown:\n{df['role'].value_counts()}")
print(f"\nrealised rows       : {df['realised'].sum():,} "
      f"({df['realised'].mean():.1%})")
print(f"  ...of which PnL==0 : {(df.loc[df['realised'],'Closed PnL']==0).sum():,}")
print(f"non-realised PnL!=0 : {(df.loc[~df['realised'],'Closed PnL']!=0).sum():,}"
      "   <- must be 0")
print(f"PnL captured        : {df.loc[df['realised'],'Closed PnL'].sum():,.0f}"
      f" of {df['Closed PnL'].sum():,.0f} total")
print(f"\naccount_day rows    : {len(ad):,}")
print(f"account_regime rows : {len(ar):,}")
print("\ntrading days per regime:")
print(ad.groupby('sentiment', observed=True)['date'].nunique())
print("\nwritten to:", OUT)
