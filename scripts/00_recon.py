"""
Layer 1 - Schema reconnaissance.
Look at the data BEFORE deciding what to do to it.
Prints only; modifies nothing.
"""
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

RAW = r"C:\Users\adith\Desktop\i"

# ----------------------------------------------------------------- sentiment
fg = pd.read_csv(f"{RAW}\\fear_greed_index.csv")
print("=" * 70)
print("FEAR & GREED INDEX")
print("=" * 70)
print(f"shape: {fg.shape}")
print("\ndtypes:\n", fg.dtypes)
print("\nnulls:\n", fg.isna().sum())
print("\nclassification value counts:\n", fg["classification"].value_counts())
print("\nvalue (index 0-100) describe:\n", fg["value"].describe())
print("\ndate range:", fg["date"].min(), "->", fg["date"].max())
print("duplicate dates:", fg["date"].duplicated().sum())

# does `value` agree with `classification`? (sanity check on label integrity)
print("\nvalue range per classification:")
print(fg.groupby("classification")["value"].agg(["min", "max", "count"]))

# ------------------------------------------------------------------- trades
tr = pd.read_csv(f"{RAW}\\historical_data.csv")
print("\n" + "=" * 70)
print("HISTORICAL TRADER DATA")
print("=" * 70)
print(f"shape: {tr.shape}")
print("\ndtypes:\n", tr.dtypes)
print("\nnulls:\n", tr.isna().sum())

print("\nunique accounts:", tr["Account"].nunique())
print("unique coins:", tr["Coin"].nunique())
print("\nSide value counts:\n", tr["Side"].value_counts(dropna=False))
print("\nDirection value counts:\n", tr["Direction"].value_counts(dropna=False))
print("\nCrossed value counts:\n", tr["Crossed"].value_counts(dropna=False))

print("\nClosed PnL describe:\n", tr["Closed PnL"].describe())
print("zero Closed PnL rows:", (tr["Closed PnL"] == 0).sum(),
      f"({(tr['Closed PnL'] == 0).mean():.1%})")
print("\nSize USD describe:\n", tr["Size USD"].describe())

# ---- TRAP 1: is `Timestamp` (epoch) precision-destroyed by scientific notation?
print("\n--- Timestamp column integrity ---")
print("Timestamp sample:\n", tr["Timestamp"].head(5).to_list())
print("unique Timestamp values:", tr["Timestamp"].nunique(), "of", len(tr), "rows")
print("Trade ID sample:\n", tr["Trade ID"].head(3).to_list())
print("unique Trade ID:", tr["Trade ID"].nunique(), "of", len(tr), "rows")

# ---- TRAP 2: is `Timestamp IST` day-first or month-first?
print("\n--- Timestamp IST format ---")
print("samples:\n", tr["Timestamp IST"].head(5).to_list())
first = tr["Timestamp IST"].astype(str).str.split("-").str[0].astype(int)
second = tr["Timestamp IST"].astype(str).str.split("-").str[1].astype(int)
print(f"field1 max={first.max()}  field2 max={second.max()}")
print("  -> if field1 max > 12 : format is DD-MM-YYYY")
print("  -> if field2 max > 12 : format is MM-DD-YYYY")

# ---- Does a `leverage` column actually exist? (PDF claimed it does)
print("\n--- Columns promised by PDF vs actually present ---")
print("actual columns:", list(tr.columns))
