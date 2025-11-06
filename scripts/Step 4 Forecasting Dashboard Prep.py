#!/usr/bin/env python
# coding: utf-8
# ☕ Coffee Shop Analytics — Step 4: Forecasting & Dashboard Prep
# Script-relative, GitHub-safe. Reads Step 1 output and exports CSVs/plots.

import itertools
import warnings
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from cycler import cycler
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
# Paths (resolved relative to this script)
# ──────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT  = SCRIPT_DIR.parent

DATA_PATH = REPO_ROOT / "data" / "processed" / "combined_coffee_data_clean.csv"
OUT_DIR   = REPO_ROOT / "data" / "processed"
VIS_DIR   = REPO_ROOT / "visuals"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

print(f"✅ Using processed data: {DATA_PATH}")
print(f"🖼️ Visuals → {VIS_DIR}")
print(f"📄 Outputs → {OUT_DIR}")

# ──────────────────────────────────────────────────────────────
# Figure autosave helper (exports every figure on plt.show)
# ──────────────────────────────────────────────────────────────
EXPORT_PREFIX = "step4"
_counter = itertools.count(1)
_orig_show = plt.show
def _save_only_new_figs(close_after=True, dpi=300):
    for m in matplotlib._pylab_helpers.Gcf.get_all_fig_managers():
        fig = m.canvas.figure
        if getattr(fig, "_exported", False): continue
        out = VIS_DIR / f"{EXPORT_PREFIX}_{next(_counter):02d}.png"
        fig.savefig(out, dpi=dpi, bbox_inches="tight"); fig._exported = True
    if close_after: plt.close("all")
def _show_and_export(*args, **kwargs):
    _save_only_new_figs(close_after=True); return _orig_show(*args, **kwargs)
plt.show = _show_and_export

# ──────────────────────────────────────────────────────────────
# Theme
# ──────────────────────────────────────────────────────────────
COLORS = {
    "NAVY":"#1F4E79","STEEL":"#6BA3C8","LIGHT":"#ADCFE3",
    "KPI_GREEN":"#00A65A","GOLD":"#F2C14E","TEXT":"#444444",
    "GRID":"#E6EEF5","BG":"#FFFFFF"
}
plt.rcParams.update({
    "figure.facecolor":COLORS["BG"],"axes.facecolor":COLORS["BG"],"savefig.facecolor":COLORS["BG"],
    "axes.edgecolor":COLORS["GRID"],"axes.labelcolor":COLORS["TEXT"],"xtick.color":COLORS["TEXT"],
    "ytick.color":COLORS["TEXT"],"grid.color":COLORS["GRID"],"axes.grid":True,"grid.linestyle":"-","grid.linewidth":0.6,
    "axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","axes.titlesize":14,"axes.labelsize":12,
    "font.size":11,"lines.linewidth":2.0,"legend.frameon":False,"legend.fontsize":10
})
plt.rcParams["axes.prop_cycle"] = cycler(color=[COLORS["NAVY"], COLORS["STEEL"], COLORS["KPI_GREEN"], COLORS["LIGHT"]])

# ──────────────────────────────────────────────────────────────
# Load processed data
# ──────────────────────────────────────────────────────────────
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Processed file not found at {DATA_PATH}. Run Step 1 first.")

df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.sort_values("Date").dropna(subset=["Date"])

# Safety: numeric
for c in ["Net Sales"]:
    if c in df.columns and df[c].dtype == "object":
        df[c] = (df[c].astype(str)
                    .str.replace("$","",regex=False)
                    .str.replace(",","",regex=False)
                    .str.replace("(","-",regex=False)
                    .str.replace(")","",regex=False))
        df[c] = pd.to_numeric(df[c], errors="coerce")

# ──────────────────────────────────────────────────────────────
# Aggregate daily series + helpers
# ──────────────────────────────────────────────────────────────
daily = df.groupby("Date").agg(
    Revenue=("Net Sales","sum"),
    Transactions=("Transaction ID","count")
).fillna(0.0)

if daily.empty:
    print("ℹ️ No rows after aggregation; nothing to forecast.")
    daily.to_csv(OUT_DIR/"daily_summary.csv")
    raise SystemExit(0)

daily["DOW"] = daily.index.dayofweek

# Export daily summary (for Tableau)
daily.to_csv(OUT_DIR/"daily_summary.csv")
print("💾 Exported daily_summary.csv")

# ──────────────────────────────────────────────────────────────
# YoY apples-to-apples comparison (Jan–Oct of each year)
# ──────────────────────────────────────────────────────────────
df["Year"]  = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
jan_oct = df[df["Month"] <= 10]
yoy = jan_oct.groupby("Year").agg(
    Revenue_JanOct=("Net Sales","sum"),
    Transactions=("Transaction ID","count")
).round(2)
yoy.to_csv(OUT_DIR/"yoy_jan_oct.csv")
print("💾 Exported yoy_jan_oct.csv")

# ──────────────────────────────────────────────────────────────
# Baseline seasonal forecast:
#  - Blend of last-7 / last-30 / last-90 day means
#  - Day-of-week multiplicative factors
# ──────────────────────────────────────────────────────────────
def weighted_baseline(series: pd.Series) -> float:
    l7  = series.tail(7).mean()  if len(series) >= 7  else series.mean()
    l30 = series.tail(30).mean() if len(series) >= 30 else series.mean()
    l90 = series.tail(90).mean() if len(series) >= 90 else series.mean()
    return 0.5*l7 + 0.3*l30 + 0.2*l90

# Train/Validation split: validate on the last full month in the data if possible
last_date = daily.index.max()
train_cut = (last_date.replace(day=1) - pd.Timedelta(days=1))  # end of prior month
train = daily[daily.index <= train_cut]
test  = daily[daily.index >  train_cut]

if len(train) == 0 or len(test) == 0:
    print("ℹ️ Not enough data for a proper holdout month; skipping validation.")
    dow_fac_train = daily.groupby("DOW")["Revenue"].mean() / daily["Revenue"].mean()
    base = weighted_baseline(daily["Revenue"])
    val_metrics = None
else:
    dow_fac_train = train.groupby("DOW")["Revenue"].mean() / train["Revenue"].mean()
    base = weighted_baseline(train["Revenue"])

    pred = pd.Series(
        [base * dow_fac_train.get(d, 1.0) for d in test["DOW"].values],
        index=test.index, name="Pred"
    )

    # Validation metrics
    mae  = mean_absolute_error(test["Revenue"], pred)
    rmse = np.sqrt(mean_squared_error(test["Revenue"], pred))
    mape = (np.abs((test["Revenue"] - pred) / np.where(test["Revenue"]==0, 1, test["Revenue"]))
            .mean()*100)
    val_metrics = {"MAE": mae, "RMSE": rmse, "MAPE": mape}
    print(f"📊 Validation on {test.index.min().date()}–{test.index.max().date()} "
          f"| MAE: {mae:,.2f} | RMSE: {rmse:,.2f} | MAPE: {mape:,.2f}%")

# Plot validation (if available)
if val_metrics is not None:
    plt.figure(figsize=(12,6))
    plt.plot(train["Revenue"].tail(30), label="Train (last 30d)")
    plt.plot(test["Revenue"], label="Actual (holdout)")
    plt.plot(pred, "--", label="Baseline Forecast")
    plt.title("Holdout Validation")
    plt.legend()
    plt.tight_layout(); plt.show()

# ──────────────────────────────────────────────────────────────
# 30-day forward forecast
# ──────────────────────────────────────────────────────────────
dow_fac_full = daily.groupby("DOW")["Revenue"].mean() / daily["Revenue"].mean()
base_full = weighted_baseline(daily["Revenue"])

future_dates = pd.date_range(daily.index.max() + pd.Timedelta(days=1), periods=30, freq="D")
future = pd.DataFrame(index=future_dates)
future["DOW"] = future.index.dayofweek
future["Forecast"] = [base_full * dow_fac_full.get(d, 1.0) for d in future["DOW"]]

# Simple 95% CI using validation RMSE (fallback to std if no validation)
if val_metrics is not None and np.isfinite(val_metrics["RMSE"]):
    rmse = val_metrics["RMSE"]
else:
    rmse = daily["Revenue"].std()
future["Lower_CI"] = future["Forecast"] - 1.96*rmse
future["Upper_CI"] = future["Forecast"] + 1.96*rmse

future[["Forecast","Lower_CI","Upper_CI"]].to_csv(OUT_DIR/"forecast_30days.csv")
print("💾 Exported forecast_30days.csv")

# Plot recent history + forecast
plt.figure(figsize=(13,6))
plt.plot(daily["Revenue"].tail(90), label="Recent Revenue", color=COLORS["NAVY"])
plt.plot(future["Forecast"], label="Forecast (30d)", color=COLORS["KPI_GREEN"], linestyle="--")
plt.fill_between(future.index, future["Lower_CI"], future["Upper_CI"], alpha=0.15)
plt.title("30-Day Revenue Forecast")
plt.legend(); plt.tight_layout(); plt.show()

# ──────────────────────────────────────────────────────────────
# Exports useful for Tableau/dashboard
# ──────────────────────────────────────────────────────────────
# Monthly revenue by year
monthly = df.groupby([df["Date"].dt.year, df["Date"].dt.to_period("M")])["Net Sales"].sum()
monthly.index = monthly.index.set_names(["Year","MonthPeriod"])
monthly = monthly.reset_index()
monthly["Month"] = monthly["MonthPeriod"].dt.to_timestamp()
monthly = monthly.drop(columns=["MonthPeriod"]).sort_values(["Year","Month"])
monthly.to_csv(OUT_DIR/"monthly_by_year.csv", index=False)
print("💾 Exported monthly_by_year.csv")

print("\n✅ Step 4 complete. Validation (if possible) printed, charts saved, and CSVs exported.")
