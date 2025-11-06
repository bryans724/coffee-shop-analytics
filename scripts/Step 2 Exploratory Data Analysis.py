#!/usr/bin/env python
# coding: utf-8
# ☕ Coffee Shop Analytics — Step 2: Exploratory Data Analysis (script-relative, GitHub-safe)

import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from cycler import cycler

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
# Paths (resolved relative to this script)
# ──────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

DATA_PATH = REPO_ROOT / "data" / "processed" / "combined_coffee_data_clean.csv"
VIS_DIR = REPO_ROOT / "visuals"
VIS_DIR.mkdir(parents=True, exist_ok=True)

print(f"✅ Using processed data: {DATA_PATH}")
print(f"🖼️ Visuals will be saved to: {VIS_DIR}")

# ──────────────────────────────────────────────────────────────
# Figure autosave helper (exports every figure you create on plt.show())
# ──────────────────────────────────────────────────────────────
EXPORT_PREFIX = "step2"
_counter = itertools.count(1)
_orig_show = plt.show

def _save_only_new_figs(close_after=True, dpi=300):
    # Export any figures not yet exported, then optionally close
    for m in matplotlib._pylab_helpers.Gcf.get_all_fig_managers():
        fig = m.canvas.figure
        if getattr(fig, "_exported", False):
            continue
        out = VIS_DIR / f"{EXPORT_PREFIX}_{next(_counter):02d}.png"
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        fig._exported = True
    if close_after:
        plt.close("all")

def _show_and_export(*args, **kwargs):
    _save_only_new_figs(close_after=True)
    return _orig_show(*args, **kwargs)

plt.show = _show_and_export

# ──────────────────────────────────────────────────────────────
# Theme
# ──────────────────────────────────────────────────────────────
COLORS = {
    "NAVY":      "#1F4E79",
    "STEEL":     "#6BA3C8",
    "LIGHT":     "#ADCFE3",
    "KPI_GREEN": "#00A65A",
    "GOLD":      "#F2C14E",
    "TEXT":      "#444444",
    "GRID":      "#E6EEF5",
    "BG":        "#FFFFFF",
}
plt.rcParams.update({
    "figure.facecolor": COLORS["BG"],
    "axes.facecolor": COLORS["BG"],
    "savefig.facecolor": COLORS["BG"],
    "axes.edgecolor": COLORS["GRID"],
    "axes.labelcolor": COLORS["TEXT"],
    "xtick.color": COLORS["TEXT"],
    "ytick.color": COLORS["TEXT"],
    "grid.color": COLORS["GRID"],
    "axes.grid": True,
    "grid.linestyle": "-",
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "font.size": 11,
    "lines.linewidth": 2.0,
    "legend.frameon": False,
    "legend.fontsize": 10,
})
plt.rcParams["axes.prop_cycle"] = cycler(color=[
    COLORS["NAVY"], COLORS["STEEL"], COLORS["KPI_GREEN"], COLORS["LIGHT"]
])

# ──────────────────────────────────────────────────────────────
# Load
# ──────────────────────────────────────────────────────────────
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Processed file not found at {DATA_PATH}. "
        f"Run Step 1 to generate it."
    )

df = pd.read_csv(DATA_PATH)
print(f"✅ Loaded {len(df):,} rows")

# Ensure essential fields are present / correctly typed
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Derive Hour if missing or empty
if "Hour" not in df.columns or df["Hour"].isna().all():
    if "Time" in df.columns:
        df["Hour"] = pd.to_datetime(df["Time"], format="%H:%M:%S", errors="coerce").dt.hour
    else:
        df["Hour"] = np.nan

# Day-of-week canonicalization
if "Day_of_Week" not in df.columns:
    df["Day_of_Week"] = df["Date"].dt.day_name()

# Month/Year if missing
if "Month" not in df.columns:
    df["Month"] = df["Date"].dt.month
if "Year" not in df.columns:
    df["Year"] = df["Date"].dt.year

# Modifiers flag (robust to Square naming)
if "Has_Modifiers" not in df.columns and "Modifiers Applied" in df.columns:
    df["Has_Modifiers"] = df["Modifiers Applied"].notna()
if "Has_Customer_ID" not in df.columns and "Customer ID" in df.columns:
    df["Has_Customer_ID"] = df["Customer ID"].notna()

# Numeric cleaning safeguard (if Step 1 wasn’t run)
for c in ["Gross Sales", "Discounts", "Net Sales", "Tax"]:
    if c in df.columns and df[c].dtype == "object":
        df[c] = (df[c].astype(str)
                    .str.replace("$", "", regex=False)
                    .str.replace(",", "", regex=False)
                    .str.replace("(", "-", regex=False)
                    .str.replace(")", "", regex=False))
        df[c] = pd.to_numeric(df[c], errors="coerce")

# ──────────────────────────────────────────────────────────────
# Summary stats
# ──────────────────────────────────────────────────────────────
print("\n===== BASIC SUMMARY =====")
date_min, date_max = df["Date"].min(), df["Date"].max()
print(f"📅 Range: {date_min.date()} → {date_max.date()}")
print(f"💰 Total Net Sales: ${df['Net Sales'].sum():,.2f}")
print(f"🧾 Transactions: {len(df):,}")

# ──────────────────────────────────────────────────────────────
# Hourly / Day-of-Week / Monthly views
# ──────────────────────────────────────────────────────────────
print("\nBuilding hourly/day-of-week/monthly views...")

hourly = (
    df.groupby("Hour")
      .agg(Net_Sales=("Net Sales", "sum"),
           Transactions=("Net Sales", "count"))
      .sort_index()
)
dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
daily = (
    df.groupby("Day_of_Week")
      .agg(Net_Sales=("Net Sales","sum"),
           Transactions=("Net Sales","count"))
      .reindex(dow_order)
)
monthly = (
    df.groupby(df["Date"].dt.to_period("M"))["Net Sales"]
      .sum()
      .to_timestamp()
)

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
hourly["Net_Sales"].plot(kind="bar", ax=axes[0,0], color=COLORS["STEEL"], title="Total Revenue by Hour")
hourly["Transactions"].plot(kind="bar", ax=axes[0,1], color=COLORS["LIGHT"], title="Transactions by Hour")
daily["Net_Sales"].plot(kind="bar", ax=axes[1,0], color=COLORS["STEEL"], title="Revenue by Day of Week")
monthly.plot(ax=axes[1,1], color=COLORS["NAVY"], marker="o", title="Monthly Revenue Trend")
for ax in axes.flat:
    ax.set_xlabel("")
plt.tight_layout(); plt.show()

# ──────────────────────────────────────────────────────────────
# Category & Item Performance (if columns exist)
# ──────────────────────────────────────────────────────────────
has_category = "Category" in df.columns
has_item     = "Item" in df.columns

if has_category:
    cat_rev = df.groupby("Category")["Net Sales"].sum().sort_values(ascending=False)
    cat_cnt = df.groupby("Category")["Net Sales"].count().sort_values(ascending=False)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    cat_rev.plot(kind="barh", ax=ax[0], color=COLORS["STEEL"], title="Revenue by Category")
    cat_cnt.plot(kind="barh", ax=ax[1], color=COLORS["LIGHT"], title="Transactions by Category")
    ax[0].invert_yaxis(); ax[1].invert_yaxis()
    plt.tight_layout(); plt.show()

if has_item:
    item_rev = (df.groupby("Item")["Net Sales"].sum()
                  .sort_values(ascending=False)
                  .head(15))
    item_cnt = (df.groupby("Item")["Net Sales"].count()
                  .sort_values(ascending=False)
                  .head(15))
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    item_rev.plot(kind="barh", ax=ax[0], color=COLORS["STEEL"], title="Top 15 Items by Revenue")
    item_cnt.plot(kind="barh", ax=ax[1], color=COLORS["LIGHT"], title="Top 15 Items by Count")
    ax[0].invert_yaxis(); ax[1].invert_yaxis()
    plt.tight_layout(); plt.show()

# ──────────────────────────────────────────────────────────────
# Modifiers impact (if Has_Modifiers exists)
# ──────────────────────────────────────────────────────────────
if "Has_Modifiers" in df.columns:
    print("\n===== Modifiers impact =====")
    mod_stats = df.groupby("Has_Modifiers")["Net Sales"].agg(["mean","median","count","sum"]).round(2)
    print(mod_stats)

    grp = df.groupby(["Has_Modifiers", "Hour"])["Net Sales"].sum().unstack(0).fillna(0)
    fig, ax = plt.subplots(figsize=(12,5))
    if True in grp.columns:
        ax.plot(grp.index, grp[True].values, label="With Modifiers", marker="o")
    if False in grp.columns:
        ax.plot(grp.index, grp[False].values, label="No Modifiers", marker="o")
    ax.set_title("Hourly Revenue: With vs Without Modifiers")
    ax.set_xlabel("Hour")
    ax.legend()
    plt.tight_layout(); plt.show()

# ──────────────────────────────────────────────────────────────
# Peak hour & weekday highlights (printed)
# ──────────────────────────────────────────────────────────────
peak_hour = hourly["Net_Sales"].idxmax() if not hourly.empty else None
peak_dow  = daily["Net_Sales"].idxmax() if not daily.empty else None
if peak_hour is not None:
    print(f"\n⏰ Peak revenue hour: {int(peak_hour)}:00–{int(peak_hour)+1}:00")
if peak_dow is not None:
    print(f"📈 Peak revenue weekday: {peak_dow}")

# ──────────────────────────────────────────────────────────────
# Save summarized tables (optional, useful for Tableau or README)
# ──────────────────────────────────────────────────────────────
summary_dir = REPO_ROOT / "data" / "processed"
summary_dir.mkdir(parents=True, exist_ok=True)

hourly.to_csv(summary_dir / "hourly_summary.csv")
daily.to_csv(summary_dir / "dow_summary.csv")
monthly.to_csv(summary_dir / "monthly_summary.csv")

if has_category:
    cat_rev.to_csv(summary_dir / "category_revenue.csv", header=["Net_Sales"])
    cat_cnt.to_csv(summary_dir / "category_transactions.csv", header=["Transactions"])
if has_item:
    item_rev.to_csv(summary_dir / "top_items_revenue.csv", header=["Net_Sales"])
    item_cnt.to_csv(summary_dir / "top_items_count.csv", header=["Transactions"])

print("\n✅ Step 2 complete. Charts saved and summaries exported.")
