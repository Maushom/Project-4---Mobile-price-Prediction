
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_theme(style="whitegrid", palette="viridis")
Path("figures").mkdir(exist_ok=True)

df = pd.read_csv("data/raw.csv")

# =========================================================
# 1. DATA EXPLORATION
# =========================================================
print("=" * 60)
print("SHAPE:", df.shape)
print("=" * 60)
print("\nDTYPES:\n", df.dtypes)
print("\nMISSING VALUES:\n", df.isna().sum()[df.isna().sum() > 0])
print("\nDUPLICATE ROWS:", df.duplicated().sum())
print("\nDESCRIBE (numeric):\n", df.describe().T)
print("\nUNIQUE VALUES (categorical):")
for col in ["color", "processor", "ai_lens"]:
    print(f"  {col}: {sorted(df[col].unique())}")

# =========================================================
# 2. DATA PREPROCESSING
# =========================================================

# --- 2a. Fix inconsistent casing in categorical columns ---
df["color"] = df["color"].str.strip().str.title()
df["processor"] = df["processor"].str.strip()
df["ai_lens"] = df["ai_lens"].str.strip().str.title()

# --- 2b. Remove exact duplicate rows ---
n_before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"\nDropped {n_before - len(df)} duplicate rows.")

# --- 2c. Handle missing values ---
# rear_camera, battery_capacity: impute with median grouped by processor tier
# (more accurate than a single global median, since specs correlate with processor)
for col in ["rear_camera", "battery_capacity"]:
    df[col] = df.groupby("processor")[col].transform(lambda s: s.fillna(s.median()))
    df[col] = df[col].fillna(df[col].median())  # safety net for any residual NaNs
remaining_na = df.isna().sum()
remaining_na = remaining_na[remaining_na > 0]
print("\nMissing values after imputation:\n", remaining_na if len(remaining_na) else "None")

# --- 2d. Outlier handling on target (price) using IQR method ---
Q1, Q3 = df["price"].quantile([0.25, 0.75])
IQR = Q3 - Q1
lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
n_outliers = ((df["price"] < lower) | (df["price"] > upper)).sum()
print(f"\nPrice outliers detected (IQR method): {n_outliers}")
print(f"Bounds: [{lower:.2f}, {upper:.2f}]")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.boxplot(x=df["price"], ax=axes[0], color="#4C72B0")
axes[0].set_title("Price distribution (before outlier removal)")
df_clean = df[(df["price"] >= lower) & (df["price"] <= upper)].reset_index(drop=True)
sns.boxplot(x=df_clean["price"], ax=axes[1], color="#55A868")
axes[1].set_title("Price distribution (after outlier removal)")
plt.tight_layout()
plt.savefig("figures/01_price_outliers.png", dpi=150)
plt.close()

df = df_clean
print(f"\nFinal cleaned shape: {df.shape}")

# --- 2e. Extract brand from model (useful engineered feature, drop noisy raw model string) ---
df["brand"] = df["model"].str.split().str[0]

# =========================================================
# 3. QUICK EDA VISUALIZATIONS
# =========================================================

# Price distribution
plt.figure(figsize=(7, 4))
sns.histplot(df["price"], kde=True, color="#4C72B0")
plt.title("Distribution of Mobile Phone Prices")
plt.xlabel("Price")
plt.tight_layout()
plt.savefig("figures/02_price_distribution.png", dpi=150)
plt.close()

# Correlation heatmap (numeric features)
plt.figure(figsize=(8, 6))
numeric_cols = ["memory", "ram", "battery_capacity", "rear_camera",
                 "front_camera", "mobile_height", "price"]
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap (Numeric Features)")
plt.tight_layout()
plt.savefig("figures/03_correlation_heatmap.png", dpi=150)
plt.close()

# Price by processor tier
plt.figure(figsize=(9, 4.5))
order = df.groupby("processor")["price"].median().sort_values().index
sns.boxplot(data=df, x="processor", y="price", order=order, palette="viridis")
plt.xticks(rotation=20)
plt.title("Price by Processor Tier")
plt.tight_layout()
plt.savefig("figures/04_price_by_processor.png", dpi=150)
plt.close()

# Price vs RAM
plt.figure(figsize=(7, 4.5))
sns.scatterplot(data=df, x="ram", y="price", hue="ai_lens", alpha=0.6, palette="Set1")
plt.title("Price vs RAM (colored by AI Lens presence)")
plt.tight_layout()
plt.savefig("figures/05_price_vs_ram.png", dpi=150)
plt.close()

df.to_csv("data/cleaned.csv", index=False)
print("\nSaved cleaned dataset -> data/cleaned.csv")
print("Saved 4 EDA figures -> figures/")
