"""Layer 1b - confirm date parsing + overlap between the two datasets."""
import pandas as pd

RAW = r"C:\Users\adith\Desktop\i"

tr = pd.read_csv(f"{RAW}\\historical_data.csv")
fg = pd.read_csv(f"{RAW}\\fear_greed_index.csv")

# dayfirst=True is REQUIRED: recon proved field1 max = 31 -> DD-MM-YYYY
ts = pd.to_datetime(tr["Timestamp IST"], format="%d-%m-%Y %H:%M")
print("trade datetime range :", ts.min(), "->", ts.max())
print("distinct trade days  :", ts.dt.date.nunique())

fg["date"] = pd.to_datetime(fg["date"])
print("sentiment range      :", fg["date"].min().date(), "->", fg["date"].max().date())

trade_days = set(ts.dt.date)
sent_days = set(fg["date"].dt.date)
overlap = trade_days & sent_days
print(f"\ntrade days          : {len(trade_days)}")
print(f"trade days WITH sentiment : {len(overlap)}")
print(f"trade days WITHOUT        : {len(trade_days - sent_days)}")
missing = sorted(trade_days - sent_days)
if missing:
    print("  missing examples:", missing[:5], "...", missing[-3:])

# how many TRADES would be lost, not just days
tr["_d"] = ts.dt.date
lost = (~tr["_d"].isin(sent_days)).sum()
print(f"trades that would be dropped by inner join: {lost} ({lost/len(tr):.2%})")

# per-account volume: are 32 accounts evenly weighted, or is it 1 whale?
print("\ntrades per account (top 8):")
print(tr["Account"].value_counts().head(8))
print("\nshare of all trades held by top account: "
      f"{tr['Account'].value_counts().iloc[0] / len(tr):.1%}")

pnl_by_acct = tr.groupby("Account")["Closed PnL"].sum().sort_values(ascending=False)
print("\ntotal PnL by account (top 5 / bottom 5):")
print(pnl_by_acct.head(5))
print(pnl_by_acct.tail(5))
print(f"\nnet PnL across all accounts: {pnl_by_acct.sum():,.0f}")
print(f"profitable accounts: {(pnl_by_acct > 0).sum()} of {len(pnl_by_acct)}")
