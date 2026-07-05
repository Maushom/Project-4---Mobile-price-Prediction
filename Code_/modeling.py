
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set_theme(style="whitegrid")

X = pd.read_csv("data/X_features.csv")
y = pd.read_csv("data/y_target.csv").iloc[:, 0]

# =========================================================
# 1. TRAIN / TEST SPLIT
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

# Scale features for linear models (tree models don't need it, but it's harmless)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================================================
# 2. MODEL BUILDING — train several candidates
# =========================================================
models = {
    "Linear Regression": (LinearRegression(), True),
    "Ridge Regression":  (Ridge(alpha=1.0), True),
    "Decision Tree":     (DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=42), False),
    "Random Forest":     (RandomForestRegressor(n_estimators=300, max_depth=12,
                                                 min_samples_leaf=3, random_state=42, n_jobs=-1), False),
    "Gradient Boosting": (GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                                      learning_rate=0.05, random_state=42), False),
}

results = []
fitted_models = {}

for name, (model, needs_scaling) in models.items():
    Xtr = X_train_scaled if needs_scaling else X_train
    Xte = X_test_scaled if needs_scaling else X_test

    model.fit(Xtr, y_train)
    preds = model.predict(Xte)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    mape = np.mean(np.abs((y_test - preds) / y_test)) * 100

    # 5-fold CV on training data for robustness check (R2)
    Xcv = X_train_scaled if needs_scaling else X_train
    cv_scores = cross_val_score(model, Xcv, y_train, cv=5, scoring="r2")

    results.append({
        "Model": name, "MAE": mae, "RMSE": rmse, "R2": r2, "MAPE (%)": mape,
        "CV R2 (mean)": cv_scores.mean(), "CV R2 (std)": cv_scores.std()
    })
    fitted_models[name] = model
    print(f"{name:20s}  MAE={mae:8.2f}  RMSE={rmse:8.2f}  R2={r2:.4f}  "
          f"MAPE={mape:6.2f}%  CV-R2={cv_scores.mean():.4f}(+/-{cv_scores.std():.4f})")

results_df = pd.DataFrame(results).sort_values("R2", ascending=False).reset_index(drop=True)
results_df.to_csv("data/model_comparison.csv", index=False)
print("\n=== Model Comparison (sorted by test R2) ===")
print(results_df.to_string(index=False))

best_model_name = results_df.iloc[0]["Model"]
best_model = fitted_models[best_model_name]
print(f"\nBest model: {best_model_name}")

# =========================================================
# 3. HYPERPARAMETER TUNING for the best tree-based model (Random Forest / GB)
# =========================================================
if best_model_name in ("Random Forest", "Gradient Boosting"):
    if best_model_name == "Random Forest":
        param_grid = {"n_estimators": [200, 300], "max_depth": [8, 12, None],
                       "min_samples_leaf": [2, 3, 5]}
        base = RandomForestRegressor(random_state=42, n_jobs=-1)
    else:
        param_grid = {"n_estimators": [200, 300], "max_depth": [2, 3, 4],
                       "learning_rate": [0.03, 0.05, 0.1]}
        base = GradientBoostingRegressor(random_state=42)

    grid = GridSearchCV(base, param_grid, cv=5, scoring="r2", n_jobs=-1)
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    preds = best_model.predict(X_test)
    r2_tuned = r2_score(y_test, preds)
    mae_tuned = mean_absolute_error(y_test, preds)
    rmse_tuned = np.sqrt(mean_squared_error(y_test, preds))
    print(f"\nTuned {best_model_name}: best params = {grid.best_params_}")
    print(f"Tuned performance -> MAE={mae_tuned:.2f}  RMSE={rmse_tuned:.2f}  R2={r2_tuned:.4f}")
else:
    preds = best_model.predict(X_test_scaled)
    r2_tuned, mae_tuned, rmse_tuned = r2_score(y_test, preds), mean_absolute_error(y_test, preds), np.sqrt(mean_squared_error(y_test, preds))

# =========================================================
# 4. VISUALIZATIONS: model comparison + predicted vs actual + residuals
# =========================================================
plt.figure(figsize=(8, 4.5))
sns.barplot(data=results_df, x="R2", y="Model", palette="viridis")
plt.title("Model Comparison — Test R² Score")
plt.xlabel("R² Score")
plt.tight_layout()
plt.savefig("figures/08_model_comparison_r2.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 4.5))
sns.barplot(data=results_df, x="MAE", y="Model", palette="magma")
plt.title("Model Comparison — Mean Absolute Error (lower = better)")
plt.xlabel("MAE")
plt.tight_layout()
plt.savefig("figures/09_model_comparison_mae.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
axes[0].scatter(y_test, preds, alpha=0.5, color="#4C72B0")
lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
axes[0].plot(lims, lims, "r--", lw=2, label="Perfect prediction")
axes[0].set_xlabel("Actual Price")
axes[0].set_ylabel("Predicted Price")
axes[0].set_title(f"Predicted vs Actual — {best_model_name} (Tuned)")
axes[0].legend()

residuals = y_test - preds
axes[1].scatter(preds, residuals, alpha=0.5, color="#C44E52")
axes[1].axhline(0, color="black", linestyle="--")
axes[1].set_xlabel("Predicted Price")
axes[1].set_ylabel("Residual (Actual − Predicted)")
axes[1].set_title("Residual Plot")
plt.tight_layout()
plt.savefig("figures/10_predictions_and_residuals.png", dpi=150)
plt.close()

# =========================================================
# 5. FEATURE IMPORTANCE ANALYSIS (from the best model)
# =========================================================
if hasattr(best_model, "feature_importances_"):
    importances = pd.Series(best_model.feature_importances_, index=X.columns).sort_values(ascending=False)
elif hasattr(best_model, "coef_"):
    importances = pd.Series(np.abs(best_model.coef_), index=X.columns).sort_values(ascending=False)
else:
    importances = pd.Series(dtype=float)

print("\n=== Top 10 Feature Importances (best model) ===")
print(importances.head(10))

plt.figure(figsize=(8, 6))
top_imp = importances.head(12)
sns.barplot(x=top_imp.values, y=top_imp.index, palette="viridis")
plt.title(f"Feature Importance — {best_model_name}")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("figures/11_feature_importance.png", dpi=150)
plt.close()

importances.to_csv("data/feature_importance.csv", header=["importance"])

# Save final summary as JSON for the report generator
summary = {
    "best_model": best_model_name,
    "test_R2": round(float(r2_tuned), 4),
    "test_MAE": round(float(mae_tuned), 2),
    "test_RMSE": round(float(rmse_tuned), 2),
    "top_5_features": importances.head(5).round(4).to_dict(),
    "all_model_results": results_df.round(4).to_dict(orient="records"),
}
with open("data/final_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nSaved model comparison, feature importances, and figures.")
print("Saved final_summary.json for report generation.")
