#!/usr/bin/env python
# coding: utf-8
# ☕ Coffee Shop Analytics — Step 1: Load & Explore (script-relative, single-file or year-folders)

import os
import warnings
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from cycler import cycler

warnings.filterwarnings("ignore")

print("✅ Libraries imported successfully!")
print("="*60)

# -------------------------------------------------------------------
# PATHS (RESOLVED RELATIVE TO THIS SCRIPT, NOT THE SHELL CWD)
# -------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

base_path = REPO_ROOT / "data" / "raw"               # raw folder (single file OR 2023/2024/2025 subfolders)
processed_path = REPO_ROOT / "data" / "processed"    # processed output
processed_file = processed_path / "combined_coffee_data_clean.csv"
visuals_dir = REPO_ROOT / "visuals"

visuals_dir.mkdir(parents=True, exist_ok=True)
processed_path.mkdir(parents=True, exist_ok=True)
base_path.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------
# SINGLE-FILE SYNTHETIC MODE (NEW): ./data/raw/sample_transactions_sanitized.csv
# -------------------------------------------------------------------
single_file = base_path / "sample_transactions_sanitized.csv"
df = None
if single_file.exists():
    df = pd.read_csv(single_file, low_memory=False)
    print(f"✅ Loaded single synthetic CSV: {single_file} ({len(df):,} rows)")
else:
    print("============================================================")
    print("🔍 LOADING YOUR SQUARE POS DATA...")
    print("============================================================")

    # Original behavior: look for year subfolders 2023/2024/2025
    years = ["2023", "2024", "2025"]
    all_frames = []
    for yr in years:
        year_dir = base_path / yr
        files = []
        if year_dir.is_dir():
            files = [p for p in year_dir.glob("*.csv")]
        print(f"📁 Found {len(files)} files in {yr} folder")

        for fp in files:
            try:
                temp = pd.read_csv(fp, low_memory=False)
                temp["source_file"] = fp.name
                all_frames.append(temp)
            except Exception as e:
                print(f"  ⚠️ Skipping {fp}: {e}")

    if len(all_frames) == 0:
        print("\n📊 Total files to process: 0")
        print("❌ No CSV files found! Check your folder structure.")
        print("Make sure your folders are named '2023', '2024', '2025',")
        print(f"or place a single file at: {single_file}")
        raise SystemExit(1)

    print(f"\n📊 Total files to process: {len(all_frames)}")
    df = pd.concat(all_frames, ignore_index=True)

# -------------------------------------------------------------------
# OPTIONAL: Matplotlib auto-save helper (as in your original)
# -------------------------------------------------------------------
EXPORT_PREFIX = "step1"
_counter = itertools.count(1)
_orig_show = plt.show
def _save_only_new_figs(close_after=True, dpi=300):
    for m in matplotlib._pylab_helpers.Gcf.get_all_fig_managers():
        fig = m.canvas.figure
        if getattr(fig, "_exported", False):
            continue
        out = visuals_dir / f"{EXPORT_PREFIX}_{next(_counter):02d}.png"
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        fig._exported = True
    if close_after:
        plt.close('all')
def _show_and_export(*args, **kwargs):
    _save_only_new_figs(close_after=True)
    return _orig_show(*args, **kwargs)
plt.show = _show_and_export

# Minimal visual theme (unchanged styling)
COLORS = {
    "NAVY":"#1F4E79","STEEL":"#6BA3C8","LIGHT":"#ADCFE3",
    "KPI_GREEN":"#00A65A","GRID":"#E6EEF5","BG":"#FFFFFF","TEXT":"#444"
}
plt.rcParams.update({
    "figure.facecolor":COLORS["BG"], "axes.facecolor":COLORS["BG"],
    "savefig.facecolor":COLORS["BG"], "axes.edgecolor":COLORS["GRID"],
    "axes.labelcolor":COLORS["TEXT"], "xtick.color":COLORS["TEXT"],
    "ytick.color":COLORS["TEXT"], "grid.color":COLORS["GRID"],
    "axes.grid":True, "grid.linestyle":"-", "grid.linewidth":0.6,
    "axes.spines.top":False, "axes.spines.right":False,
    "axes.titleweight":"bold", "axes.titlesize":14, "axes.labelsize":12,
    "font.size":11, "lines.linewidth":2, "legend.frameon":False
})
plt.rcParams["axes.prop_cycle"] = cycler(color=[COLORS["NAVY"], COLORS["STEEL"], COLORS["KPI_GREEN"], COLORS["LIGHT"]])

# -------------------------------------------------------------------
# BASIC EXPLORATION
# -------------------------------------------------------------------
print("\n============================================================")
print("📋 INITIAL DATA EXPLORATION")
print("============================================================")
print("\nFirst 3 rows of your data:")
print(df.head(3))
print("\nColumns:")
print(df.columns.tolist())

# -------------------------------------------------------------------
# CLEAN MONEY COLUMNS
# -------------------------------------------------------------------
money_cols = ['Gross Sales','Discounts','Net Sales','Tax']
for col in money_cols:
    if col in df.columns:
        df[col] = (
            df[col].astype(str)
            .str.replace('$','', regex=False)
            .str.replace(',','', regex=False)
            .str.replace('(','-', regex=False)
            .str.replace(')','', regex=False)
        )
        df[col] = pd.to_numeric(df[col], errors='coerce')

# -------------------------------------------------------------------
# DATE/TIME FEATURES & FLAGS
# -------------------------------------------------------------------
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
if 'Time' in df.columns:
    df['Hour'] = pd.to_datetime(df['Time'], format='%H:%M:%S', errors='coerce').dt.hour
else:
    df['Hour'] = np.nan
df['Day_of_Week'] = df['Date'].dt.day_name()
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year
df['Quarter'] = 'Q' + df['Date'].dt.quarter.astype(str)
df['Is_Weekend'] = df['Date'].dt.dayofweek.isin([5,6])

# Flags robust to Square column variants
df['Has_Customer_ID'] = False
if 'Customer ID' in df.columns:
    df['Has_Customer_ID'] = df['Customer ID'].notna()
elif 'Customer' in df.columns:
    df['Has_Customer_ID'] = df['Customer'].notna()

df['Has_Modifiers'] = False
if 'Modifiers Applied' in df.columns:
    df['Has_Modifiers'] = df['Modifiers Applied'].notna()
elif 'Modifiers' in df.columns:
    df['Has_Modifiers'] = df['Modifiers'].notna()

df['Has_Discount'] = False
if 'Discounts' in df.columns:
    df['Has_Discount'] = df['Discounts'] > 0

# -------------------------------------------------------------------
# QUICK METRICS
# -------------------------------------------------------------------
print("\n============================================================")
print("📊 KEY METRICS")
print("============================================================")
total_rev = df['Net Sales'].sum() if 'Net Sales' in df.columns else np.nan
print(f"💰 Total Revenue: ${total_rev:,.2f}")
print(f"🧾 Total Rows: {len(df):,}")

# -------------------------------------------------------------------
# SAVE PROCESSED
# -------------------------------------------------------------------
df.to_csv(processed_file, index=False)
print(f"\n💾 Saved processed data → {processed_file}")
