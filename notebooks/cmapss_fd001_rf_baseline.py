# %% [markdown]
"""
CMAPSS FD001 — Baseline RUL Prediction Model (Random Forest)
================================================================

Trains a Random Forest regression model to predict Remaining Useful Life
(RUL) from sensor readings, using the labeled training data produced by
cmapss_fd001_eda.py. Evaluates on the official FD001 test split and saves
the trained model to disk for reuse.

INPUT
-----
Reads: data/processed/cmapss_fd001_train_labeled.csv
       (produced by cmapss_fd001_eda.py — run that first if this file is
       missing)
Reads: data/raw/cmapss/test_FD001.txt, data/raw/cmapss/RUL_FD001.txt
       (for held-out evaluation, matching the official CMAPSS scoring setup)

OUTPUT
------
Writes: models/cmapss_fd001_rf_baseline.pkl   (trained model + metadata)
Writes: notebooks/outputs/04_rul_predictions_vs_actual.png
Writes: notebooks/outputs/05_feature_importance.png

MODELING APPROACH
------------------
- Features: the 3 operational settings + all 21 sensors (flat/near-constant
  sensors are dropped automatically based on training-set variance, same
  logic as the EDA script).
- RUL clipping: real engines don't degrade measurably until late in life —
  early-cycle RUL labels are somewhat arbitrary since sensors look "healthy"
  regardless of true RUL. Following common CMAPSS practice, RUL is capped
  at 125 cycles during training, so the model isn't misled by flat sensor
  readings paired with wildly different RUL labels early in an engine's life.
- Test-set evaluation follows the official CMAPSS protocol: for each test
  engine, take its LAST available cycle as the prediction point, compare
  against the true RUL in RUL_FD001.txt.

METRICS REPORTED
-----------------
- MAE (Mean Absolute Error): average cycles off, in plain terms.
- RMSE (Root Mean Squared Error): penalizes large misses more heavily.
- NASA scoring function: the official CMAPSS competition metric, which
  penalizes late predictions (predicting more RUL than actual — i.e.
  failing to warn in time) more heavily than early predictions. This is
  the metric used in the original NASA benchmark papers.
"""

# %%
# ---------------------------------------------------------------------------
# Imports and paths
# ---------------------------------------------------------------------------
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "cmapss"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "notebooks" / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

LABELED_TRAIN_PATH = PROCESSED_DIR / "cmapss_fd001_train_labeled.csv"
TEST_PATH = DATA_DIR / "test_FD001.txt"
RUL_PATH = DATA_DIR / "RUL_FD001.txt"

if not LABELED_TRAIN_PATH.exists():
    raise FileNotFoundError(
        f"Labeled training data not found at {LABELED_TRAIN_PATH}\n"
        f"Run cmapss_fd001_eda.py first — it produces this file."
    )
for p in (TEST_PATH, RUL_PATH):
    if not p.exists():
        raise FileNotFoundError(f"Expected file not found: {p}")

RUL_CAP = 125  # standard CMAPSS practice, see module docstring

# %%
# ---------------------------------------------------------------------------
# Column definitions (must match cmapss_fd001_eda.py)
# ---------------------------------------------------------------------------
INDEX_COLS = ["unit_number", "time_in_cycles"]
SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_RAW_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS


def load_cmapss_file(path: Path) -> pd.DataFrame:
    """Load one CMAPSS train/test file (see cmapss_fd001_eda.py for details
    on the trailing-whitespace handling)."""
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    df = df.iloc[:, : len(ALL_RAW_COLS)]
    df.columns = ALL_RAW_COLS
    return df


# %%
# ---------------------------------------------------------------------------
# Load labeled training data
# ---------------------------------------------------------------------------
train_df = pd.read_csv(LABELED_TRAIN_PATH)
print(f"Loaded labeled training data: {train_df.shape}")

# Apply the RUL cap (see module docstring for rationale)
train_df["RUL_capped"] = train_df["RUL"].clip(upper=RUL_CAP)

# %%
# ---------------------------------------------------------------------------
# Select feature columns (drop near-constant sensors, same rule as EDA)
# ---------------------------------------------------------------------------
sensor_std = train_df[SENSOR_COLS].std()
flat_sensors = sensor_std[sensor_std < 0.01].index.tolist()
feature_cols = [c for c in (SETTING_COLS + SENSOR_COLS) if c not in flat_sensors]

print(f"Dropped {len(flat_sensors)} near-constant sensors: {flat_sensors}")
print(f"Using {len(feature_cols)} features: {feature_cols}")

X_train = train_df[feature_cols]
y_train = train_df["RUL_capped"]

# %%
# ---------------------------------------------------------------------------
# Train the Random Forest baseline
# ---------------------------------------------------------------------------
# Modest tree count/depth for a *baseline* — enough to be a meaningful
# reference point without heavy tuning. Revisit if accuracy needs to improve.
model = RandomForestRegressor(
    n_estimators=150,
    max_depth=12,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1,
)

print("Training Random Forest...")
model.fit(X_train, y_train)
print("Training complete.")

# %%
# ---------------------------------------------------------------------------
# Prepare the held-out test set (official CMAPSS evaluation protocol)
# ---------------------------------------------------------------------------
test_df = load_cmapss_file(TEST_PATH)

# Official protocol: only the LAST recorded cycle of each test engine is
# used for prediction, since that's the point at which RUL_FD001.txt gives
# the ground-truth answer.
last_cycle_idx = test_df.groupby("unit_number")["time_in_cycles"].idxmax()
test_last_cycle = test_df.loc[last_cycle_idx].reset_index(drop=True)

rul_df = pd.read_csv(RUL_PATH, sep=r"\s+", header=None, engine="python")
rul_df.columns = ["RUL_true"]
rul_df["unit_number"] = rul_df.index + 1

test_eval = test_last_cycle.merge(rul_df, on="unit_number")
print(f"Test engines for evaluation: {len(test_eval)}")

X_test = test_eval[feature_cols]
y_test_true = test_eval["RUL_true"].clip(upper=RUL_CAP)  # cap ground truth too, for a fair comparison

# %%
# ---------------------------------------------------------------------------
# Predict and evaluate
# ---------------------------------------------------------------------------
y_test_pred = model.predict(X_test)

mae = mean_absolute_error(y_test_true, y_test_pred)
rmse = np.sqrt(mean_squared_error(y_test_true, y_test_pred))


def nasa_scoring_function(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Official NASA CMAPSS scoring function.

    Penalizes late predictions (predicted RUL > true RUL, i.e. the model
    was overconfident the engine had more life left) more heavily than
    early predictions, since underestimating failure risk is operationally
    worse than a false alarm.
    """
    diff = y_pred - y_true
    score = np.where(diff < 0, np.exp(-diff / 13) - 1, np.exp(diff / 10) - 1)
    return float(np.sum(score))


nasa_score = nasa_scoring_function(y_test_true.values, y_test_pred)

print("=" * 60)
print("TEST SET EVALUATION (official FD001 test split)")
print("=" * 60)
print(f"MAE:        {mae:.2f} cycles")
print(f"RMSE:       {rmse:.2f} cycles")
print(f"NASA score: {nasa_score:.1f}  (lower is better; official FD001 baselines score ~500-1500)")

# %%
# ---------------------------------------------------------------------------
# PLOT — Predicted vs. actual RUL on the test set
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(y_test_true, y_test_pred, alpha=0.6, color="#5300b7", edgecolor="white")
lims = [0, max(y_test_true.max(), y_test_pred.max()) + 5]
ax.plot(lims, lims, "k--", alpha=0.5, label="Perfect prediction")
ax.set_xlabel("True RUL (capped at 125)")
ax.set_ylabel("Predicted RUL")
ax.set_title("FD001 — Random Forest Baseline: Predicted vs. Actual RUL")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "04_rul_predictions_vs_actual.png", dpi=150)
plt.show()
print(f"Saved: {OUTPUT_DIR / '04_rul_predictions_vs_actual.png'}")

# %%
# ---------------------------------------------------------------------------
# PLOT — Feature importance
# ---------------------------------------------------------------------------
importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, max(4, len(feature_cols) * 0.3)))
ax.barh(importances.index, importances.values, color="#5300b7")
ax.set_xlabel("Feature importance")
ax.set_title("FD001 — Random Forest Feature Importance")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "05_feature_importance.png", dpi=150)
plt.show()
print(f"Saved: {OUTPUT_DIR / '05_feature_importance.png'}")

print("\nTop 5 most important features:")
print(importances.sort_values(ascending=False).head(5))

# %%
# ---------------------------------------------------------------------------
# Save the trained model
# ---------------------------------------------------------------------------
# Bundling the model with its metadata (feature list, RUL cap) so any code
# that loads this .pkl later knows exactly what inputs it expects, without
# needing to duplicate that knowledge elsewhere.
model_bundle = {
    "model": model,
    "feature_cols": feature_cols,
    "rul_cap": RUL_CAP,
    "flat_sensors_dropped": flat_sensors,
    "test_mae": mae,
    "test_rmse": rmse,
    "test_nasa_score": nasa_score,
}

MODEL_PATH = MODELS_DIR / "cmapss_fd001_rf_baseline.pkl"
with open(MODEL_PATH, "wb") as f:
    pickle.dump(model_bundle, f)

print(f"\nModel saved to: {MODEL_PATH}")

# %%
# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("=" * 60)
print("DONE")
print("=" * 60)
print(f"Model file:  {MODEL_PATH}")
print(f"Plots saved: {OUTPUT_DIR}")
print()
print("To reload this model elsewhere:")
print("    import pickle")
print(f"    with open('{MODEL_PATH.relative_to(PROJECT_ROOT)}', 'rb') as f:")
print("        bundle = pickle.load(f)")
print("    model = bundle['model']")
print("    feature_cols = bundle['feature_cols']")
print("    prediction = model.predict(new_data[feature_cols])")