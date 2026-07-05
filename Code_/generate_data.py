
import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)
N = 2000

brands = ["Galactic", "Zenith", "Orion", "Nimbus", "Vortex", "Pulse", "Aether"]
models = [f"{b} {s}" for b in brands for s in ["S", "S Pro", "Lite", "X", "X Ultra"]]
colors = ["Black", "White", "Blue", "Green", "Gold", "Silver", "Red", "Purple"]
processors = [
    ("Entry Quad-Core", 1),
    ("Mid Octa-Core", 2),
    ("Snapdragon-Class", 3),
    ("Flagship AI-Chip", 4),
    ("Ultra Flagship", 5),
]

df = pd.DataFrame({
    "model": np.random.choice(models, N),
    "color": np.random.choice(colors, N),
})

# Processor tier drives a lot of downstream correlated specs (as in real phones)
proc_idx = np.random.choice(len(processors), N, p=[0.15, 0.25, 0.25, 0.20, 0.15])
df["processor"] = [processors[i][0] for i in proc_idx]
proc_tier = np.array([processors[i][1] for i in proc_idx])

# Memory/RAM correlated with processor tier (higher tier -> higher spec, with noise)
memory_options = np.array([32, 64, 128, 256, 512])
ram_options = np.array([2, 3, 4, 6, 8, 12, 16])

def biased_choice(options, tier, max_tier=5, low_bias=0.6):
    """Pick an option biased toward higher values as tier increases."""
    weights = np.linspace(0.2, 1.0, len(options)) ** (1 + (max_tier - tier) * low_bias / max_tier * -1 + 1)
    weights = weights / weights.sum()
    return np.random.choice(options, p=weights)

df["memory"] = [biased_choice(memory_options, t) for t in proc_tier]
df["ram"] = [biased_choice(ram_options, t) for t in proc_tier]
df["battery_capacity"] = (3000 + proc_tier * 300 + np.random.normal(0, 400, N)).clip(2500, 7000).round(-1).astype(int)
df["rear_camera"] = (12 + proc_tier * 8 + np.random.normal(0, 6, N)).clip(8, 200).round(1)
df["front_camera"] = (5 + proc_tier * 3 + np.random.normal(0, 3, N)).clip(2, 60).round(1)
df["ai_lens"] = np.where(proc_tier >= 3, np.random.choice(["Yes", "No"], N, p=[0.75, 0.25]),
                          np.random.choice(["Yes", "No"], N, p=[0.15, 0.85]))
df["mobile_height"] = np.random.normal(160, 6, N).round(1)  # near-irrelevant "decoy" feature

# ---- Price generation: nonlinear, realistic, with noise & a few missing/outlier injections ----
ai_premium = np.where(df["ai_lens"] == "Yes", 60, 0)
price = (
    40
    + df["ram"] * 28
    + np.log1p(df["memory"]) * 55
    + proc_tier ** 1.8 * 45
    + df["rear_camera"] * 1.8
    + df["front_camera"] * 1.1
    + df["battery_capacity"] * 0.02
    + ai_premium
    + np.random.normal(0, 35, N)          # market noise
)
df["price"] = price.round(2).clip(80, None)

# Inject realistic messiness: missing values, duplicate rows, an outlier batch, inconsistent casing
missing_idx = np.random.choice(N, 40, replace=False)
df.loc[missing_idx[:20], "rear_camera"] = np.nan
df.loc[missing_idx[20:], "battery_capacity"] = np.nan

dup_rows = df.sample(15, random_state=1)
df = pd.concat([df, dup_rows], ignore_index=True)

outlier_idx = np.random.choice(df.index, 6, replace=False)
df.loc[outlier_idx, "price"] = df.loc[outlier_idx, "price"] * np.random.uniform(4, 6, 6)

case_idx = np.random.choice(df.index, 30, replace=False)
df.loc[case_idx, "color"] = df.loc[case_idx, "color"].str.upper()

Path("data").mkdir(exist_ok=True)
df.to_csv("data/raw.csv", index=False)
print(f"Generated synthetic dataset: {df.shape[0]} rows, {df.shape[1]} columns -> data/raw.csv")
print(df.head())
