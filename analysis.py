
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# 1. PROJECT DIRECTORIES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR / "Data" / "Processed"
    / "gpu_benchmarks_cleaned.csv"
)

GRAPH_DIR = BASE_DIR / "Data" / "Graphs"

GRAPH_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD CLEANED DATASET
# ==========================================

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("===== EXPLORATORY DATA ANALYSIS =====")
print(f"Loaded {len(df):,} benchmark results")

METRIC = "samples_per_minute"

# Retain flagged outliers in the original dataset
# Create a separate subset for sensitivity analysis

filtered = df[df["potential_outlier"] == False].copy()

print(f"Results excluding flagged outliers: {len(filtered):,}")

# Compare equivalent workloads and backends
comparison = df[
    (df["scene"] == "monster")
    & (df["device_type"] == "OPTIX")
].copy()

# ==========================================
# 3. TOP 20 GPU PERFORMANCE
# ==========================================

gpu_summary = comparison.groupby("gpu_name")[METRIC].agg(
    median="median",
    mean="mean",
    std="std",
    count="count"
)

# Require at least 30 benchmark observations
gpu_summary = gpu_summary[
    gpu_summary["count"] >= 30
]

top_gpu = gpu_summary.sort_values(
    "median",
    ascending=False
).head(20)

if not top_gpu.empty:

    plt.figure(figsize=(12, 9))

    top_gpu["median"].sort_values().plot(
        kind="barh"
    )

    plt.title("Top 20 GPUs - Monster Scene (OptiX)")
    plt.xlabel("Median samples per minute")
    plt.ylabel("GPU model")

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "01_gpu_performance.png",
        dpi=300
    )

    plt.close()

    print("Created GPU performance graph")

# ==========================================
# 4. MANUFACTURER PERFORMANCE DISTRIBUTION
# ==========================================

manufacturers = [
    "NVIDIA",
    "AMD",
    "Intel",
    "Apple"
]

manufacturer_data = df[
    (df["scene"] == "monster")
    & (df["manufacturer"].isin(manufacturers))
]

plt.figure(figsize=(10, 6))

manufacturer_data.boxplot(
    column=METRIC,
    by="manufacturer",
    showfliers=False
)

plt.title("GPU Performance by Manufacturer - Monster")
plt.suptitle("")
plt.xlabel("Manufacturer")
plt.ylabel("Samples per minute")

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "02_manufacturer_comparison.png",
    dpi=300
)

plt.close()

print("Created manufacturer comparison graph")

# ==========================================
# 5. PERFORMANCE DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

plt.hist(
    np.log10(df[METRIC]),
    bins=80,
    edgecolor="black",
    alpha=0.7
)

plt.title("GPU Performance Distribution")
plt.xlabel("Log10 samples per minute")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "03_performance_distribution.png",
    dpi=300
)

plt.close()

print("Created performance distribution graph")

# ==========================================
# 6. RENDERING WORKLOAD COMPARISON
# ==========================================

plt.figure(figsize=(10, 6))

df.boxplot(
    column=METRIC,
    by="scene",
    showfliers=False
)

plt.title("Performance by Rendering Workload")
plt.suptitle("")
plt.xlabel("Rendering scene")
plt.ylabel("Samples per minute")

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "04_workload_comparison.png",
    dpi=300
)

plt.close()

print("Created workload comparison graph")

# ==========================================
# 7. PROCESSING BACKEND COMPARISON
# ==========================================

backend_data = df[df["scene"] == "monster"]

plt.figure(figsize=(10, 6))

backend_data.boxplot(
    column=METRIC,
    by="device_type",
    showfliers=False
)

plt.title("Processing Backend Performance - Monster")
plt.suptitle("")
plt.xlabel("Processing backend")
plt.ylabel("Samples per minute")

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "05_backend_comparison.png",
    dpi=300
)

plt.close()

print("Created processing backend graph")

# ==========================================
# 8. CORRELATION HEATMAP
# ==========================================

numeric_columns = [
    "render_time",
    "render_time_no_sync",
    "peak_memory",
    "samples_per_minute",
    "cpu_threads"
]

correlation = comparison[numeric_columns].corr(
    method="spearman"
)

fig, ax = plt.subplots(figsize=(10, 8))

heatmap = ax.imshow(
    correlation,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

fig.colorbar(heatmap)

ax.set_xticks(range(len(numeric_columns)))
ax.set_yticks(range(len(numeric_columns)))

ax.set_xticklabels(
    numeric_columns,
    rotation=45,
    ha="right"
)

ax.set_yticklabels(numeric_columns)

for i in range(len(numeric_columns)):
    for j in range(len(numeric_columns)):

        ax.text(
            j,
            i,
            f"{correlation.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.title("Spearman Correlation - Monster (OptiX)")

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "06_correlation_heatmap.png",
    dpi=300
)

plt.close()

print("Created correlation heatmap")

# ==========================================
# 9. OUTLIER SENSITIVITY ANALYSIS
# ==========================================

print("\n===== OUTLIER COMPARISON =====")

print("Median with outliers:")
print(df[METRIC].median())

print("Median excluding flagged outliers:")
print(filtered[METRIC].median())

print("Mean with outliers:")
print(df[METRIC].mean())

print("Mean excluding flagged outliers:")
print(filtered[METRIC].mean())

# ==========================================
# 10. EXPORT STATISTICAL RESULTS
# ==========================================

gpu_summary.to_csv(
    GRAPH_DIR / "gpu_performance_summary.csv"
)

correlation.to_csv(
    GRAPH_DIR / "correlation_matrix.csv"
)

print("\n===== TOP 20 GPU PERFORMANCE =====")
print(top_gpu.to_string())

print("\n===== CORRELATION MATRIX =====")
print(correlation.round(3))

print("\n===== ANALYSIS COMPLETE =====")
print("Graphs saved to:", GRAPH_DIR)
