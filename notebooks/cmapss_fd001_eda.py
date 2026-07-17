# %% [markdown]
"""
CMAPSS FD001 — Data Loader & Exploratory Data Analysis
=========================================================

Loads NASA's C-MAPSS turbofan engine degradation dataset (subset FD001),
computes Remaining Useful Life (RUL) labels for the training data, and
produces exploratory plots to understand sensor behavior as engines degrade.

FD001 is the simplest subset: single operating condition, single fault mode
(HPC degradation). Good starting point before tackling FD002-FD004, which
have multiple operating conditions and/or fault modes.

Expects raw data at: data/raw/cmapss/{train_FD001,test_FD001,RUL_FD001}.txt
(resolved relative to this file's location, two levels up).

DATASET FORMAT (for reference)
-------------------------------
Each row in train_FD001.txt / test_FD001.txt is one engine at one cycle:
    unit_number, time_in_cycles, op_setting_1, op_setting_2, op_setting_3,
    sensor_1, sensor_2, ..., sensor_21
Values are space-separated, no header row. train_FD001.txt runs each engine
until failure; test_FD001.txt stops each engine at some point before failure,
and RUL_FD001.txt gives the true remaining cycles at that stopping point for
each engine (used to score prediction models).
"""

# %%
# ---------------------------------------------------------------------------
# Imports and paths
# ---------------------------------------------------------------------------
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Resolve paths relative to THIS file's location, so it works regardless of
# what directory you launch it from.
THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parent.parent  # notebooks/ -> project root
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "cmapss"
OUTPUT_DIR = PROJECT_ROOT / "notebooks" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "train_FD001.txt"
TEST_PATH = DATA_DIR / "test_FD001.txt"
RUL_PATH = DATA_DIR / "RUL_FD001.txt"

for p in (TRAIN_PATH, TEST_PATH, RUL_PATH):
    if not p.exists():
        raise FileNotFoundError(
            f"Expected file not found: {p}\n"
            f"Check that your CMAPSS files are at: {DATA_DIR}"
        )

print(f"Reading CMAPSS FD001 from: {DATA_DIR}")

# %%
# ---------------------------------------------------------------------------
# Column names
# ---------------------------------------------------------------------------
# The raw files have no header row, so we name the columns ourselves.
# op_setting_1..3 = operational settings (altitude, Mach number, throttle
# resolver angle). sensor_1..21 = the 21 onboard sensor measurements.
INDEX_COLS = ["unit_number", "time_in_cycles"]
SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS


def load_cmapss_file(path: Path) -> pd.DataFrame:
    """Load one CMAPSS train/test file into a clean DataFrame.

    Handles the trailing-whitespace quirk in the raw files (each line ends
    with extra spaces, which would otherwise create two phantom empty
    columns if read naively with sep=" ").
    """
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df = df.iloc[:, : len(ALL_COLS)]  # drop any extra empty columns
    df.columns = ALL_COLS
    return df


# %%
# ---------------------------------------------------------------------------
# Load train, test, and RUL data
# ---------------------------------------------------------------------------
train_df = load_cmapss_file(TRAIN_PATH)
test_df = load_cmapss_file(TEST_PATH)

# RUL_FD001.txt has one value per line: the true RUL for the LAST cycle of
# each engine in test_FD001.txt, in engine-number order (no unit_number
# column, so we add one ourselves).
rul_df = pd.read_csv(RUL_PATH, sep=r"\s+", header=None, engine="python")
rul_df.columns = ["RUL"]
rul_df["unit_number"] = rul_df.index + 1

print(f"Train shape: {train_df.shape}  ({train_df['unit_number'].nunique()} engines)")
print(f"Test shape:  {test_df.shape}  ({test_df['unit_number'].nunique()} engines)")
print(f"RUL rows:    {len(rul_df)}  (should match number of test engines)")

train_df.head()

# %%
# ---------------------------------------------------------------------------
# Compute RUL labels for the TRAINING data
# ---------------------------------------------------------------------------
# In train_FD001.txt, every engine runs all the way to failure. So for any
# row, RUL = (that engine's final cycle number) - (this row's cycle number).
# This is the standard CMAPSS labeling approach used in nearly all published
# work on this dataset.
max_cycle_per_engine = train_df.groupby("unit_number")["time_in_cycles"].transform("max")
train_df["RUL"] = max_cycle_per_engine - train_df["time_in_cycles"]

print("RUL added to training data. Sample:")
train_df[["unit_number", "time_in_cycles", "RUL"]].head(10)

# %%
# ---------------------------------------------------------------------------
# Basic dataset summary
# ---------------------------------------------------------------------------
print("=" * 60)
print("DATASET SUMMARY — FD001 (train)")
print("=" * 60)
print(f"Number of engines:        {train_df['unit_number'].nunique()}")
print(f"Total rows (cycles):      {len(train_df)}")
print(f"Avg cycles per engine:    {train_df.groupby('unit_number').size().mean():.1f}")
print(f"Min cycles (shortest life): {train_df.groupby('unit_number').size().min()}")
print(f"Max cycles (longest life):  {train_df.groupby('unit_number').size().max()}")
print()
print("Missing values per column (should all be 0 for clean CMAPSS data):")
missing = train_df.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "  None — data is complete.")

# %%
# ---------------------------------------------------------------------------
# Identify "flat" sensors (constant or near-constant values)
# ---------------------------------------------------------------------------
# A known quirk of CMAPSS: several sensors barely vary because the operating
# condition is fixed in FD001. These add no predictive signal and are
# commonly dropped before model training. We flag them here rather than
# drop them, so you can decide.
sensor_std = train_df[SENSOR_COLS].std()
flat_sensors = sensor_std[sensor_std < 0.01].index.tolist()

print("Sensor standard deviations (low std = little/no variation):")
print(sensor_std.sort_values())
print()
if flat_sensors:
    print(f"Sensors with near-zero variance (candidates to drop): {flat_sensors}")
else:
    print("No near-constant sensors detected.")

# %%
# ---------------------------------------------------------------------------
# PLOT 1 — Engine lifetime distribution
# ---------------------------------------------------------------------------
lifetimes = train_df.groupby("unit_number")["time_in_cycles"].max()

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(lifetimes, bins=20, color="#5300b7", edgecolor="white")
ax.set_xlabel("Engine lifetime (cycles until failure)")
ax.set_ylabel("Number of engines")
ax.set_title("FD001 — Distribution of Engine Lifetimes (Training Set)")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "01_lifetime_distribution.png", dpi=150)
plt.show()
print(f"Saved: {OUTPUT_DIR / '01_lifetime_distribution.png'}")

# %%
# ---------------------------------------------------------------------------
# PLOT 2 — Sensor trends over time for a single engine
# ---------------------------------------------------------------------------
# Picking a handful of sensors known (from published CMAPSS analyses) to
# show clear degradation trends: sensor_2, 3, 4, 7, 11, 15.
example_unit = 1
engine_data = train_df[train_df["unit_number"] == example_unit]

trend_sensors = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "sensor_15"]
trend_sensors = [s for s in trend_sensors if s not in flat_sensors]  # skip flat ones

fig, axes = plt.subplots(len(trend_sensors), 1, figsize=(9, 2.2 * len(trend_sensors)), sharex=True)
for ax, sensor in zip(axes, trend_sensors):
    ax.plot(engine_data["time_in_cycles"], engine_data[sensor], color="#5300b7")
    ax.set_ylabel(sensor, fontsize=9)
    ax.grid(alpha=0.3)
axes[-1].set_xlabel("Time (cycles)")
fig.suptitle(f"FD001 — Sensor Trends for Engine #{example_unit} (Life to Failure)")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "02_sensor_trends_single_engine.png", dpi=150)
plt.show()
print(f"Saved: {OUTPUT_DIR / '02_sensor_trends_single_engine.png'}")

# %%
# ---------------------------------------------------------------------------
# PLOT 3 — Sensor value vs. RUL (degradation signature), across ALL engines
# ---------------------------------------------------------------------------
# This is the plot that matters most for predictive maintenance: does the
# sensor reading change predictably as RUL approaches 0? A clear
# downward/upward trend near RUL=0 means the sensor is a good failure
# predictor.
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, sensor in zip(axes.flat, trend_sensors):
    # Downsample for plotting speed/clarity: one point per (engine, RUL) pair
    sample = train_df.sample(n=min(5000, len(train_df)), random_state=42)
    ax.scatter(sample["RUL"], sample[sensor], s=3, alpha=0.3, color="#5300b7")
    ax.set_xlabel("RUL (cycles remaining)")
    ax.set_ylabel(sensor)
    ax.invert_xaxis()  # so "approaching failure" reads left-to-right
    ax.grid(alpha=0.3)
fig.suptitle("FD001 — Sensor Readings vs. Remaining Useful Life (All Engines)")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "03_sensor_vs_rul.png", dpi=150)
plt.show()
print(f"Saved: {OUTPUT_DIR / '03_sensor_vs_rul.png'}")

# %%
# ---------------------------------------------------------------------------
# Save the labeled training data for use in later modeling steps
# ---------------------------------------------------------------------------
processed_dir = PROJECT_ROOT / "data" / "processed"
processed_dir.mkdir(parents=True, exist_ok=True)
out_path = processed_dir / "cmapss_fd001_train_labeled.csv"
train_df.to_csv(out_path, index=False)
print(f"Labeled training data saved to: {out_path}")
print(f"Shape: {train_df.shape}")

# %%
# ---------------------------------------------------------------------------
# Summary / next steps
# ---------------------------------------------------------------------------
print("=" * 60)
print("DONE")
print("=" * 60)
print(f"Plots saved in:   {OUTPUT_DIR}")
print(f"Labeled CSV in:   {out_path}")
print()
print("Next steps you might want:")
print("  - Feature engineering (rolling means/std over a cycle window)")
print("  - Train a baseline RUL regression model (e.g. RandomForest)")
print("  - Wire this into the FastAPI backend as a /predict endpoint")