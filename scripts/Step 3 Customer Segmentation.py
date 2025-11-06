#!/usr/bin/env python
# coding: utf-8
# ☕ Coffee Shop Analytics — Step 3: Customer Segmentation (RFM)
# Script-relative, GitHub-safe. Reads Step 1 output and saves charts/CSVs.

import warnings
import itertools
from pathlib import Path
from datetime import timedelta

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
OUT_DIR   = REPO_ROOT / "data" / "processed"
VIS_DIR   = REPO_ROOT / "visuals"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

print(f"✅ Using processed data: {DATA_PATH}")
print(f"🖼️ Visuals → {VIS_DIR}")
print(f"📄 Outputs → {OUT_DIR}")

# ──────────────────────────────────────────────────────────────
# Figure autosave helper (exports every figure you create on plt.show())
# ──────────────────────────────────────────────────────────────
EXPORT_PREFIX = "step3"
_counter = itertools.count(1)
_orig_show = plt.show

def _save_only_new_figs(close_after=True, dpi=300):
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
        f"Processed file not found at {DATA_PATH}. Run Step 1 first."
    )

df = pd.read_csv(DATA_PATH)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Ensure customer flag exists
if "Has_Customer_ID" not in df.columns and "Customer ID" in df.columns:
    df["Has_Customer_ID"] = df["Customer ID"].notna()
elif "Has_Customer_ID" not in df.columns:
    df["Has_Customer_ID"] = False

# Filter to customers with IDs
cust = df[df["Has_Customer_ID"]].copy()
if cust.empty:
    print("ℹ️ No customer IDs available; RFM segmentation cannot be computed.")
    # Still write an empty placeholder to keep pipeline stable
    empty = pd.DataFrame(columns=["Customer ID","Recency","Frequency","Monetary",
                                  "First_Visit","Last_Visit","Avg_Transaction",
                                  "Modifier_Rate","Customer_Lifetime_Days",
                                  "R_Score","F_Score","M_Score","Segment_Score","Segment_Label"])
    empty.to_csv(OUT_DIR / "rfm_segments.csv", index=False)
    raise SystemExit(0)

print(f"👤 Customers with IDs: {cust['Customer ID'].nunique():,}")

# ──────────────────────────────────────────────────────────────
# RFM Core
# ──────────────────────────────────────────────────────────────
reference_date = cust["Date"].max() + pd.Timedelta(days=1)

rfm = cust.groupby("Customer ID").agg(
    Recency     = ("Date", lambda x: (reference_date - x.max()).days),
    Frequency   = ("Transaction ID", "count"),
    Monetary    = ("Net Sales", "sum"),
    First_Visit = ("Date", "min"),
    Last_Visit  = ("Date", "max"),
    Avg_Transaction = ("Net Sales", "mean"),
    Modifier_Rate   = ("Modifiers Applied", lambda x: x.notna().mean()*100
                       if "Modifiers Applied" in cust.columns else np.nan)
).reset_index()

rfm["Customer_Lifetime_Days"] = (rfm["Last_Visit"] - rfm["First_Visit"]).dt.days

# Quantile-based scores (1–5). Lower Recency is better (more recent) so invert labels.
rfm["R_Score"] = pd.qcut(rfm["Recency"], 5, labels=[5,4,3,2,1])
rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1,2,3,4,5])
rfm["M_Score"] = pd.qcut(rfm["Monetary"], 5, labels=[1,2,3,4,5])

rfm["Segment_Score"] = (
    rfm["R_Score"].astype(int) +
    rfm["F_Score"].astype(int) +
    rfm["M_Score"].astype(int)
)

# Simple segment labels (interpretable, portfolio-friendly)
def label_segment(row):
    r, f, m = int(row.R_Score), int(row.F_Score), int(row.M_Score)
    if r >= 4 and f >= 4 and m >= 4: return "Champions"
    if f >= 4 and m >= 3:            return "Loyal Customers"
    if r >= 4 and 2 <= f <= 3:       return "Potential Loyalists"
    if r >= 4 and f == 1:            return "New Customers"
    if 2 <= r <= 3 and f >= 3:       return "At Risk"
    if r <= 2 and f >= 4 and m >= 4: return "Can't Lose Them"
    if r <= 2 and f <= 2 and m <= 2: return "Hibernating"
    if r <= 3 and f <= 2:            return "About to Sleep"
    if m <= 2:                        return "Price Sensitive"
    return "Promising"

rfm["Segment_Label"] = rfm.apply(label_segment, axis=1)

# ──────────────────────────────────────────────────────────────
# Summaries & Exports
# ──────────────────────────────────────────────────────────────
seg_summary = rfm.groupby("Segment_Label").agg(
    Customers=("Customer ID", "count"),
    Revenue=("Monetary", "sum"),
    Avg_Recency=("Recency", "mean"),
    Avg_Frequency=("Frequency", "mean"),
    Avg_Monetary=("Monetary", "mean")
).sort_values("Revenue", ascending=False)

# Save detailed table and summary
rfm.sort_values(["Segment_Score","Monetary"], ascending=[False, False]) \
   .to_csv(OUT_DIR / "rfm_segments.csv", index=False)
seg_summary.to_csv(OUT_DIR / "rfm_segment_summary.csv")

print("\n===== RFM Segment Summary =====")
print(seg_summary.round(2))

# ──────────────────────────────────────────────────────────────
# Visuals
# ──────────────────────────────────────────────────────────────
# 1) Customers by Segment
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
seg_summary["Customers"].plot(kind="barh", ax=ax[0], color=COLORS["LIGHT"], title="Customers by Segment")
ax[0].invert_yaxis()

# 2) Revenue by Segment
seg_summary["Revenue"].plot(kind="barh", ax=ax[1], color=COLORS["STEEL"], title="Revenue by Segment")
ax[1].invert_yaxis()

plt.tight_layout(); plt.show()

# 3) R vs F bubble (size = Monetary)
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(rfm["Recency"], rfm["Frequency"], s=np.clip(rfm["Monetary"]/5, 10, 400),
           alpha=0.6, label="Customers")
ax.invert_xaxis()  # smaller recency (more recent) to the right
ax.set_title("R vs F (bubble size = Monetary)")
ax.set_xlabel("Recency (days since last purchase)")
ax.set_ylabel("Frequency (# txns)")
plt.tight_layout(); plt.show()

print("\n✅ Step 3 complete. Segments saved and charts exported.")
