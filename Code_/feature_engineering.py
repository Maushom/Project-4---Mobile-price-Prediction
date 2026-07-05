
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import mutual_info_regression, RFE
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from pathlib import Path

sns.set_theme(style="whitegrid")
df = pd.read_csv("data/cleaned.csv")

# =========================================================
# 1. FEATURE ENGINEERING
# =========================================================
# Drop the raw free-text `model` column (too high-cardinality / near-unique per
# row to be useful directly) but keep the engineered `brand` we extracted from it.
df_model = df.drop(columns=["model"])

categorical_cols = ["color", "processor", "ai_lens", "brand"]
numeric_cols = ["memory", "ram", "battery_capacity", "rear_camera",
                 "front_camera", "mobile_height"]

# One-hot encode categoricals (drop_first avoids the dummy-variable trap)
encoder = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
encoded = encoder.fit_transform(df_model[categorical_cols])
encoded_cols = encoder.get_feature_names_out(categorical_cols)
df_encoded = pd.DataFrame(encoded, columns=encoded_cols, index=df_model.index)

X = pd.concat([df_model[numeric_cols], df_encoded], axis=1)
y = df_model["price"]

print(f"Feature matrix shape after encoding: {X.shape}")
print(f"Encoded columns: {list(encoded_cols)}")

# =========================================================
# 2. FEATURE EXTRACTION / SELECTION
# =========================================================

# --- 2a. Pearson correlation with target (linear relationships only) ---
corr_with_price = X.assign(price=y).corr()["price"].drop("price").sort_values(key=abs, ascending=False)
print("\nTop 10 features by |Pearson correlation| with price:")
print(corr_with_price.head(10))

# --- 2b. Mutual information (captures nonlinear relationships too) ---
mi_scores = mutual_info_regression(X, y, random_state=42)
mi_series = pd.Series(mi_scores, index=X.columns).sort_values(ascending=False)
print("\nTop 10 features by Mutual Information with price:")
print(mi_series.head(10))

# --- 2c. Recursive Feature Elimination (linear model) ---
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)
rfe = RFE(LinearRegression(), n_features_to_select=8)
rfe.fit(X_scaled, y)
rfe_selected = X.columns[rfe.support_].tolist()
print(f"\nTop 8 features selected by RFE: {rfe_selected}")

# --- 2d. PCA (reference only — for understanding variance structure) ---
pca = PCA(n_components=min(10, X.shape[1]))
pca.fit(X_scaled)
explained = np.cumsum(pca.explained_variance_ratio_)
print(f"\nPCA: components needed for 90% variance: {np.argmax(explained >= 0.90) + 1} / {X.shape[1]}")

# --- Visualization: combined feature-extraction summary ---
fig, axes = plt.subplots(1, 2, figsize=(13, 6))

top_mi = mi_series.head(10)
axes[0].barh(top_mi.index[::-1], top_mi.values[::-1], color="#4C72B0")
axes[0].set_title("Top 10 Features — Mutual Information with Price")
axes[0].set_xlabel("MI Score")

top_corr = corr_with_price.head(10)
colors = ["#C44E52" if v < 0 else "#55A868" for v in top_corr.values[::-1]]
axes[1].barh(top_corr.index[::-1], top_corr.values[::-1], color=colors)
axes[1].set_title("Top 10 Features — Pearson Correlation with Price")
axes[1].set_xlabel("Correlation")

plt.tight_layout()
plt.savefig("figures/06_feature_extraction_summary.png", dpi=150)
plt.close()

# PCA scree plot
plt.figure(figsize=(7, 4.5))
plt.plot(range(1, len(explained) + 1), explained, marker="o", color="#4C72B0")
plt.axhline(0.90, color="gray", linestyle="--", label="90% variance")
plt.xlabel("Number of components")
plt.ylabel("Cumulative explained variance")
plt.title("PCA — Cumulative Explained Variance")
plt.legend()
plt.tight_layout()
plt.savefig("figures/07_pca_scree.png", dpi=150)
plt.close()

# =========================================================
# 3. Save artifacts for modeling stage
# =========================================================
X.to_csv("data/X_features.csv", index=False)
y.to_csv("data/y_target.csv", index=False)

selection_summary = pd.DataFrame({
    "feature": X.columns,
    "abs_pearson_corr": corr_with_price.reindex(X.columns).abs(),
    "mutual_info": mi_series.reindex(X.columns),
    "selected_by_rfe": X.columns.isin(rfe_selected)
}).sort_values("mutual_info", ascending=False)
selection_summary.to_csv("data/feature_selection_summary.csv", index=False)

print("\nSaved: data/X_features.csv, data/y_target.csv, data/feature_selection_summary.csv")
print("Saved figures: 06_feature_extraction_summary.png, 07_pca_scree.png")
