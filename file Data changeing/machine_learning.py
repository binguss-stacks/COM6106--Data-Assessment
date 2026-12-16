
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_validate
)

from sklearn.linear_model import (
    LinearRegression,
    Ridge
)

from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from sklearn.inspection import permutation_importance

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "Data" / "Processed"
GRAPH_DIR = BASE_DIR / "Data" / "Graphs"
MODEL_DIR = BASE_DIR / "Data" / "Models"

GRAPH_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATA_DIR / "gpu_model_analysis.csv"

df = pd.read_csv(INPUT_FILE)

# ==========================================
# 2. CONFIGURATION
# ==========================================

RANDOM_STATE = 42

TARGET = "samples_per_minute"

FEATURES = [
    "gpu_cores",
    "vram_gb",
    "bandwidth_gbs",
    "boost_clock",
    "tdp_watts",
    "fp32_performance"
]

print("===== GPU MACHINE LEARNING =====")

print(f"Original hardware groups: {len(df):,}")

# ==========================================
# 3. VALIDATE TRAINING DATA
# ==========================================

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna(
    subset=FEATURES + [TARGET]
).copy()

if df["hardware_group"].duplicated().any():
    raise ValueError(
        "Duplicate hardware groups detected."
    )

if len(df) < 20:
    raise ValueError(
        "Insufficient GPU models for training."
    )

X = df[FEATURES]

y = df[TARGET]

print(f"Eligible hardware groups: {len(df):,}")

# ==========================================
# 4. TRAINING AND TESTING SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)

print("\n===== DATASET SPLIT =====")

print(f"Training GPUs: {len(X_train)}")
print(f"Testing GPUs: {len(X_test)}")

print("\nTest GPU models:")

print(
    df.loc[
        X_test.index,
        ["gpu_name", "architecture"]
    ].to_string(index=False)
)

# ==========================================
# 5. DEFINE MACHINE LEARNING MODELS
# ==========================================

models = {

    "Median Baseline": DummyRegressor(
        strategy="median"
    ),

    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "Ridge Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ]),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}

# ==========================================
# 6. CROSS VALIDATION
# ==========================================

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = {
    "r2": "r2",
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error"
}

results = []
trained_models = {}
predictions = {}

# ==========================================
# 7. TRAIN AND EVALUATE MODELS
# ==========================================

for name, model in models.items():

    print(f"\n===== {name.upper()} =====")

    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        error_score="raise"
    )

    model.fit(X_train, y_train)

    predicted = model.predict(X_test)

    r2 = r2_score(
        y_test,
        predicted
    )

    mae = mean_absolute_error(
        y_test,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predicted
        )
    )

    cv_r2 = cv_results["test_r2"].mean()

    cv_r2_std = cv_results["test_r2"].std()

    cv_mae = -cv_results["test_mae"].mean()

    cv_rmse = -cv_results["test_rmse"].mean()

    results.append({
        "model": name,
        "test_r2": r2,
        "test_mae": mae,
        "test_rmse": rmse,
        "cv_r2": cv_r2,
        "cv_r2_std": cv_r2_std,
        "cv_mae": cv_mae,
        "cv_rmse": cv_rmse
    })

    trained_models[name] = model

    predictions[name] = predicted

    print(f"Test R2: {r2:.4f}")
    print(f"Test MAE: {mae:.2f}")
    print(f"Test RMSE: {rmse:.2f}")

    print(f"Cross-validation R2: {cv_r2:.4f}")
    print(f"Cross-validation MAE: {cv_mae:.2f}")
    print(f"Cross-validation RMSE: {cv_rmse:.2f}")

# ==========================================
# 8. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

# Select using training cross-validation,
# not the held-out testing results.

results_df = results_df.sort_values(
    "cv_rmse",
    ascending=True
)

results_df.to_csv(
    GRAPH_DIR / "ml_model_results.csv",
    index=False
)

print("\n===== MODEL COMPARISON =====")

print(
    results_df.round(4).to_string(index=False)
)

best_name = results_df.iloc[0]["model"]

best_model = trained_models[best_name]

print(f"\nSelected model: {best_name}")

# ==========================================
# 9. R2 COMPARISON GRAPH
# ==========================================

plt.figure(figsize=(10, 6))

plt.bar(
    results_df["model"],
    results_df["test_r2"]
)

plt.axhline(0, linestyle="--")

plt.ylabel("R2 Score")

plt.title(
    "GPU Performance Prediction - R2 Comparison"
)

plt.xticks(rotation=15)

plt.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "17_ml_r2_comparison.png",
    dpi=300
)

plt.close()

# ==========================================
# 10. ERROR COMPARISON GRAPH
# ==========================================

positions = np.arange(len(results_df))

width = 0.35

plt.figure(figsize=(11, 6))

plt.bar(
    positions - width / 2,
    results_df["test_mae"],
    width,
    label="MAE"
)

plt.bar(
    positions + width / 2,
    results_df["test_rmse"],
    width,
    label="RMSE"
)

plt.xticks(
    positions,
    results_df["model"],
    rotation=15
)

plt.ylabel("Prediction Error")

plt.title("Machine Learning Error Comparison")

plt.legend()

plt.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "18_ml_error_comparison.png",
    dpi=300
)

plt.close()

# ==========================================
# 11. ACTUAL VS PREDICTED PERFORMANCE
# ==========================================

best_predictions = predictions[best_name]

minimum = min(
    y_test.min(),
    best_predictions.min()
)

maximum = max(
    y_test.max(),
    best_predictions.max()
)

plt.figure(figsize=(8, 8))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.75
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect prediction"
)

plt.xlabel("Actual Samples per Minute")
plt.ylabel("Predicted Samples per Minute")

plt.title(
    f"Actual vs Predicted Performance\n"
    f"{best_name}"
)

plt.legend()

plt.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "19_ml_actual_vs_predicted.png",
    dpi=300
)

plt.close()

# ==========================================
# 12. RESIDUAL ANALYSIS
# ==========================================

residuals = y_test.to_numpy() - best_predictions

plt.figure(figsize=(10, 6))

plt.scatter(
    best_predictions,
    residuals,
    alpha=0.75
)

plt.axhline(
    0,
    linestyle="--"
)

plt.xlabel("Predicted Performance")
plt.ylabel("Residual Error")

plt.title(
    f"Residual Analysis - {best_name}"
)

plt.grid(alpha=0.25)

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "20_ml_residuals.png",
    dpi=300
)

plt.close()

# ==========================================
# 13. FEATURE IMPORTANCE
# ==========================================

importance = permutation_importance(
    best_model,
    X_test,
    y_test,
    scoring="neg_mean_absolute_error",
    n_repeats=30,
    random_state=RANDOM_STATE
)

importance_df = pd.DataFrame({
    "feature": FEATURES,
    "importance": importance.importances_mean,
    "standard_deviation": importance.importances_std
})

importance_df = importance_df.sort_values(
    "importance",
    ascending=False
)

importance_df.to_csv(
    GRAPH_DIR / "ml_feature_importance.csv",
    index=False
)

print("\n===== FEATURE IMPORTANCE =====")

print(importance_df.to_string(index=False))

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["feature"],
    importance_df["importance"],
    xerr=importance_df["standard_deviation"]
)

plt.gca().invert_yaxis()

plt.xlabel("Increase in MAE after permutation")

plt.title(
    f"Permutation Feature Importance\n"
    f"{best_name}"
)

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "21_ml_feature_importance.png",
    dpi=300
)

plt.close()

# ==========================================
# 14. EXPORT INDIVIDUAL PREDICTIONS
# ==========================================

prediction_df = df.loc[
    X_test.index,
    [
        "hardware_group",
        "gpu_name",
        "architecture"
    ]
].copy()

prediction_df["actual_performance"] = (
    y_test.to_numpy()
)

for name, predicted in predictions.items():

    column_name = (
        name.lower().replace(" ", "_")
    )

    prediction_df[column_name] = predicted

prediction_df["selected_model_prediction"] = (
    best_predictions
)

prediction_df["absolute_error"] = np.abs(
    residuals
)

prediction_df.to_csv(
    GRAPH_DIR / "ml_predictions.csv",
    index=False
)

print("\n===== INDIVIDUAL GPU PREDICTIONS =====")

print(
    prediction_df.round(2).to_string(index=False)
)

# ==========================================
# 15. SAVE TRAINED MODEL
# ==========================================

model_package = {
    "model": best_model,
    "model_name": best_name,
    "features": FEATURES,
    "target": TARGET,
    "manufacturer": "NVIDIA",
    "scene": "monster",
    "backend": "OPTIX",
    "blender_version": "4.5.0",
    "validation_status": "Provisional",
    "feature_minimums": X_train.min().to_dict(),
    "feature_maximums": X_train.max().to_dict()
}

joblib.dump(
    model_package,
    MODEL_DIR / "gpu_performance_model.joblib"
)

# ==========================================
# 16. COMPLETION
# ==========================================

print("\n===== MACHINE LEARNING COMPLETE =====")

print(f"Selected model: {best_name}")

print(
    f"Model saved to: "
    f"{MODEL_DIR / 'gpu_performance_model.joblib'}"
)

print(f"Graphs saved to: {GRAPH_DIR}")

print(
    "Results remain provisional until "
    "hardware specifications are verified."
)
