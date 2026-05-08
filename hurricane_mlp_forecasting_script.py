import copy
import glob
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, TensorDataset

warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

DATA_DIR = "ML_2026A2_Hurricane_dataset"

# ── Reproducibility ──────────────────────────────────────────────────────────
RANDOM_STATE = 42

# ── Sampling cap for training speed (set to None to use all data) ─────────────
MAX_TRAIN_SAMPLES = 400_000
MAX_VAL_SAMPLES = 100_000
MAX_TEST_SAMPLES = None  # keep full test set for honest evaluation

# ── Hyperparameters ──────────────────────────────────────────────────────────
HIDDEN_DIMS = [256, 128, 64]
DROPOUT_RATES = [0.3, 0.3, 0.2]
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 2048
MAX_EPOCHS = 150
PATIENCE = 12
MIN_DELTA = 1e-5


VARIABLES = [
    "Rainf_tavg",
    "Wind_f_inst",
    "Psurf_f_inst",
    "SWdown_f_tavg",
    "LWdown_f_tavg",
    "Wind_dir_p1000",
]


def load_month_all_vars(year: int, month: int) -> pd.DataFrame:
    """Load all 6 variables for one (year, month) and return a merged DataFrame
    with columns [longitude, latitude, date, var1, var2, ...].
    Processes one month at a time to keep peak memory low."""
    key_cols = ["longitude", "latitude", "year", "month", "day"]
    merged_month = None
    for var in VARIABLES:
        fpath = os.path.join(DATA_DIR, var, f"{var}_{year}_{month}.csv")
        if not os.path.exists(fpath):
            return None
        df = pd.read_csv(
            fpath,
            dtype={
                "longitude": "float32",
                "latitude": "float32",
                "year": "int16",
                "month": "int8",
                "day": "int8",
            },
        )
        hour_cols = [c for c in df.columns if c.startswith("data_hour_")]
        df[var] = df[hour_cols].mean(axis=1).astype("float32")
        df = df[key_cols + [var]]
        if merged_month is None:
            merged_month = df
        else:
            merged_month = merged_month.merge(df, on=key_cols, how="inner")
    # Create date column
    merged_month["date"] = pd.to_datetime(
        {
            "year": merged_month["year"],
            "month": merged_month["month"],
            "day": merged_month["day"],
        }
    )
    merged_month.drop(columns=["year", "month", "day"], inplace=True)
    return merged_month


print("Loading all months (month-by-month to conserve memory) ...")
monthly_chunks = []
for year in [2023, 2024, 2025]:
    for month in range(1, 13):
        chunk = load_month_all_vars(year, month)
        if chunk is not None:
            monthly_chunks.append(chunk)
            print(f"  {year}-{month:02d}: {len(chunk):,} rows", flush=True)

print("Concatenating ...")
merged = pd.concat(monthly_chunks, ignore_index=True)
del monthly_chunks
merged.sort_values(["longitude", "latitude", "date"], inplace=True)
merged.reset_index(drop=True, inplace=True)
print(f"Merged dataset: {merged.shape}")
print(f"Date range: {merged['date'].min()} — {merged['date'].max()}")

# ── Basic statistics ─────────────────────────────────────────────────────────
print("Unique locations:", merged[["longitude", "latitude"]].drop_duplicates().shape[0])
print("Unique dates    :", merged["date"].nunique())
print()
print(merged[VARIABLES].describe().round(4))


TARGET_VARS = ["Rainf_tavg", "Wind_f_inst", "Psurf_f_inst", "Wind_dir_p1000"]

# ── Spatial / temporal features ───────────────────────────────────────────────
merged["lat_norm"] = (merged["latitude"] / 90.0).astype("float32")
merged["lon_norm"] = (merged["longitude"] / 180.0).astype("float32")
doy = merged["date"].dt.dayofyear.astype("float32")
merged["doy_sin"] = np.sin(2 * np.pi * doy / 365.25).astype("float32")
merged["doy_cos"] = np.cos(2 * np.pi * doy / 365.25).astype("float32")

FEATURE_COLS = ["lat_norm", "lon_norm", "doy_sin", "doy_cos"] + VARIABLES
print("Feature columns:", FEATURE_COLS)

# ── 7-day-ahead labels via self-join ─────────────────────────────────────────
# Shift the target date 7 days backward so that the *future* row aligns with the *current* date
label_df = merged[["longitude", "latitude", "date"] + TARGET_VARS].copy()
label_df["date"] = label_df["date"] - pd.Timedelta(days=7)
label_df.rename(columns={v: f"label_{v}" for v in TARGET_VARS}, inplace=True)

dataset = merged.merge(label_df, on=["longitude", "latitude", "date"], how="inner")
print(f"Dataset after 7-day join: {dataset.shape}")
print(
    f"Sample date range (features): {dataset['date'].min()} — {dataset['date'].max()}"
)

LABEL_COLS = [f"label_{v}" for v in TARGET_VARS]
dataset[LABEL_COLS].describe().round(6)


train_mask = dataset["date"] < "2024-07-01"
val_mask = (dataset["date"] >= "2024-07-01") & (dataset["date"] < "2025-01-01")
test_mask = dataset["date"] >= "2025-01-01"

print(f"Train samples : {train_mask.sum():,}")
print(f"Val   samples : {val_mask.sum():,}")
print(f"Test  samples : {test_mask.sum():,}")
print(f"Total         : {len(dataset):,}")

X_train_full = dataset[train_mask][FEATURE_COLS].values
y_train_full = dataset[train_mask][LABEL_COLS].values
X_val_full = dataset[val_mask][FEATURE_COLS].values
y_val_full = dataset[val_mask][LABEL_COLS].values
X_test = dataset[test_mask][FEATURE_COLS].values.astype("float32")
y_test = dataset[test_mask][LABEL_COLS].values.astype("float32")

# Stratified random sample for train & val (keeps class balance by date)
rng = np.random.default_rng(RANDOM_STATE)
if MAX_TRAIN_SAMPLES and len(X_train_full) > MAX_TRAIN_SAMPLES:
    idx = rng.choice(len(X_train_full), MAX_TRAIN_SAMPLES, replace=False)
    X_train = X_train_full[idx].astype("float32")
    y_train = y_train_full[idx].astype("float32")
else:
    X_train = X_train_full.astype("float32")
    y_train = y_train_full.astype("float32")

if MAX_VAL_SAMPLES and len(X_val_full) > MAX_VAL_SAMPLES:
    idx = rng.choice(len(X_val_full), MAX_VAL_SAMPLES, replace=False)
    X_val = X_val_full[idx].astype("float32")
    y_val = y_val_full[idx].astype("float32")
else:
    X_val = X_val_full.astype("float32")
    y_val = y_val_full.astype("float32")

print(f"\nUsed for training  : {len(X_train):,}")
print(f"Used for validation: {len(X_val):,}")
print(f"Used for test      : {len(X_test):,}")

# ── StandardScaler fitted on training data only ──────────────────────────────
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_sc = scaler_X.fit_transform(X_train)
X_val_sc = scaler_X.transform(X_val)
X_test_sc = scaler_X.transform(X_test)

y_train_sc = scaler_y.fit_transform(y_train)
y_val_sc = scaler_y.transform(y_val)
# y_test labels kept in original scale for evaluation

print("\nScaling complete.")


class HurricaneMLP(nn.Module):
    """Multi-output MLP for 7-day hurricane forecast."""

    def __init__(
        self, input_dim: int, hidden_dims: list, dropout_rates: list, output_dim: int
    ):
        super().__init__()
        assert len(hidden_dims) == len(dropout_rates)
        layers = []
        prev_dim = input_dim
        for h_dim, drop in zip(hidden_dims, dropout_rates):
            layers += [
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(drop),
            ]
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


INPUT_DIM = len(FEATURE_COLS)  # 10
OUTPUT_DIM = len(TARGET_VARS)  # 4

model = HurricaneMLP(INPUT_DIM, HIDDEN_DIMS, DROPOUT_RATES, OUTPUT_DIM).to(DEVICE)
print(model)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nTrainable parameters: {total_params:,}")


# ── DataLoaders ───────────────────────────────────────────────────────────────
def make_loader(X, y, batch_size, shuffle=True):
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    ds = TensorDataset(Xt, yt)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )


train_loader = make_loader(X_train_sc, y_train_sc, BATCH_SIZE, shuffle=True)
val_loader = make_loader(X_val_sc, y_val_sc, BATCH_SIZE, shuffle=False)

# ── Optimiser & scheduler ─────────────────────────────────────────────────────
criterion = nn.MSELoss()
optimiser = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimiser, mode="min", factor=0.5, patience=5
)

# ── Training loop ─────────────────────────────────────────────────────────────
train_losses, val_losses = [], []
best_val_loss = float("inf")
best_state = None
patience_count = 0

for epoch in range(1, MAX_EPOCHS + 1):
    # --- train ---
    model.train()
    running_loss = 0.0
    for Xb, yb in train_loader:
        Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
        optimiser.zero_grad()
        loss = criterion(model(Xb), yb)
        loss.backward()
        optimiser.step()
        running_loss += loss.item() * len(Xb)
    train_loss = running_loss / len(train_loader.dataset)

    # --- validate ---
    model.eval()
    running_vloss = 0.0
    with torch.no_grad():
        for Xb, yb in val_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            running_vloss += criterion(model(Xb), yb).item() * len(Xb)
    val_loss = running_vloss / len(val_loader.dataset)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    scheduler.step(val_loss)

    if epoch % 10 == 0 or epoch == 1:
        print(
            f"Epoch {epoch:3d}/{MAX_EPOCHS}  train_MSE={train_loss:.5f}  val_MSE={val_loss:.5f}"
        )

    # --- early stopping ---
    if val_loss < best_val_loss - MIN_DELTA:
        best_val_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())
        patience_count = 0
    else:
        patience_count += 1
        if patience_count >= PATIENCE:
            print(f"Early stopping triggered at epoch {epoch}")
            break

model.load_state_dict(best_state)
print(f"\nBest validation MSE: {best_val_loss:.5f}")


# ── Training curve ────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(train_losses, label="Training MSE")
ax.plot(val_losses, label="Validation MSE")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE (standardised scale)")
ax.set_title("Training and Validation Loss Curves")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("training_curve.png", dpi=150)
plt.show()
print("Saved training_curve.png")


model.eval()
X_test_t = torch.tensor(X_test_sc, dtype=torch.float32).to(DEVICE)

# Predict in batches to avoid OOM
preds_scaled = []
with torch.no_grad():
    for start in range(0, len(X_test_t), BATCH_SIZE * 4):
        batch = X_test_t[start : start + BATCH_SIZE * 4]
        preds_scaled.append(model(batch).cpu().numpy())

preds_scaled = np.vstack(preds_scaled)
y_pred = scaler_y.inverse_transform(preds_scaled).astype("float32")

print("Prediction shape:", y_pred.shape)
print("True shape      :", y_test.shape)


# ── Per-target metrics ────────────────────────────────────────────────────────
TARGET_LABELS = [
    "Rainf_tavg (kg m⁻² s⁻¹)",
    "Wind_f_inst (m s⁻¹)",
    "Psurf_f_inst (Pa)",
    "Wind_dir_p1000 (°)",
]

results = []
for i, label in enumerate(TARGET_LABELS):
    yt, yp = y_test[:, i], y_pred[:, i]
    rmse = np.sqrt(mean_squared_error(yt, yp))
    mae = mean_absolute_error(yt, yp)
    r2 = r2_score(yt, yp)
    results.append({"Target": label, "RMSE": rmse, "MAE": mae, "R²": r2})

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))


# ── True vs Predicted scatter plots ──────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
short_labels = ["Rain Rate", "Wind Speed", "Surface Pressure", "Wind Direction"]

for i, (ax, slabel) in enumerate(zip(axes.flat, short_labels)):
    yt, yp = y_test[:, i], y_pred[:, i]
    # sample 5000 points for readability
    idx = np.random.choice(len(yt), min(5000, len(yt)), replace=False)
    ax.scatter(yt[idx], yp[idx], alpha=0.3, s=5, color="steelblue")
    mn = min(yt[idx].min(), yp[idx].min())
    mx = max(yt[idx].max(), yp[idx].max())
    ax.plot([mn, mx], [mn, mx], "r--", lw=1.5, label="Perfect fit")
    ax.set_xlabel(f"True {slabel}")
    ax.set_ylabel(f"Predicted {slabel}")
    r2 = r2_score(yt, yp)
    ax.set_title(f"{slabel}  (R²={r2:.3f})")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.suptitle("Test Set: True vs Predicted (7-day ahead forecast)", fontsize=13)
plt.tight_layout()
plt.savefig("true_vs_predicted.png", dpi=150)
plt.show()
print("Saved true_vs_predicted.png")


output_cols = {}
for i, var in enumerate(TARGET_VARS):
    output_cols[f"true_{var}"] = y_test[:, i]
    output_cols[f"pred_{var}"] = y_pred[:, i]

output_df = pd.DataFrame(output_cols)
output_df.to_csv("model_test_predictions.csv", index=False)
print(f"Saved model_test_predictions.csv  ({len(output_df):,} rows)")
output_df.head()


# ── Summary ───────────────────────────────────────────────────────────────────
print("=" * 60)
print("FINAL TEST-SET PERFORMANCE SUMMARY")
print("=" * 60)
print(results_df.to_string(index=False))
print("=" * 60)
print(f"Total training instances used : {len(X_train):,}")
print(f"Total validation instances    : {len(X_val):,}")
print(f"Total test instances          : {len(X_test):,}")
print(f"Grand total (feature rows)    : {len(X_train) + len(X_val) + len(X_test):,}")
