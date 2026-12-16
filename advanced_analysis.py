
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import kruskal, spearmanr, pearsonr
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "Data" / "Processed"
GRAPH_DIR = BASE_DIR / "Data" / "Graphs"

GRAPH_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATA_DIR / "gpu_analysis_ready.csv"

df = pd.read_csv(INPUT_FILE, low_memory=False)

# ==========================================
# 2. ANALYSIS CONFIGURATION
# ==========================================

MANUFACTURER = "NVIDIA"
SCENE = "monster"
BACKEND = "OPTIX"

MINIMUM_BENCHMARKS = 10
MINIMUM_ARCHITECTURE_MODELS = 3

TARGET = "samples_per_minute"

FEATURES = [
    "gpu_cores",
    "vram_gb",
    "bandwidth_gbs",
    "boost_clock",
    "tdp_watts",
    "fp32_performance"
]

print("===== ADVANCED GPU ANALYSIS =====")

print(f"Original records: {len(df):,}")

# ==========================================
# 3. CONTROL EXPERIMENTAL VARIABLES
# ==========================================

filtered = df[
    df["manufacturer"].eq(MANUFACTURER)
    & df["scene"].eq(SCENE)
    & df["device_type"].eq(BACKEND)
].copy()

print("\n===== CONTROLLED DATASET =====")

print(f"Manufacturer: {MANUFACTURER}")
print(f"Rendering scene: {SCENE}")
print(f"Processing backend: {BACKEND}")

print(f"Benchmark records: {len(filtered):,}")

if filtered.empty:
    raise ValueError("No records match the selected filters.")

# ==========================================
# 4. AGGREGATE BY HARDWARE GROUP
# ==========================================

aggregation = {
    "gpu_name": "first",
    "architecture": "first",
    TARGET: "median"
}

for feature in FEATURES:
    aggregation[feature] = "first"

models = filtered.groupby(
    "hardware_group"
).agg(aggregation)

models["benchmark_count"] = filtered.groupby(
    "hardware_group"
).size()

models = models[
    models["benchmark_count"] >= MINIMUM_BENCHMARKS
].copy()

if len(models) < 3:
    raise ValueError("Insufficient GPU models for analysis.")

models.to_csv(
    DATA_DIR / "gpu_model_analysis.csv"
)

print("\n===== GPU MODEL AGGREGATION =====")

print(f"Eligible hardware groups: {len(models):,}")

print(
    f"Represented benchmark records: "
    f"{models['benchmark_count'].sum():,}"
)

# ==========================================
# 5. ARCHITECTURE PERFORMANCE ANALYSIS
# ==========================================

architecture_summary = models.groupby(
    "architecture"
).agg(
    median_performance=(TARGET, "median"),
    mean_performance=(TARGET, "mean"),
    minimum_performance=(TARGET, "min"),
    maximum_performance=(TARGET, "max"),
    standard_deviation=(TARGET, "std"),
    gpu_models=(TARGET, "size"),
    benchmark_records=("benchmark_count", "sum")
)

architecture_summary = architecture_summary[
    architecture_summary["gpu_models"]
    >= MINIMUM_ARCHITECTURE_MODELS
].sort_values(
    "median_performance",
    ascending=False
)

architecture_summary.to_csv(
    GRAPH_DIR / "architecture_performance.csv"
)

print("\n===== ARCHITECTURE PERFORMANCE =====")

print(architecture_summary.to_string())

# ==========================================
# 6. ARCHITECTURE PERFORMANCE GRAPH
# ==========================================

if not architecture_summary.empty:

    plt.figure(figsize=(12, 7))

    plt.barh(
        architecture_summary.index,
        architecture_summary["median_performance"]
    )

    plt.gca().invert_yaxis()

    plt.xlabel("Median Samples per Minute")
    plt.ylabel("GPU Architecture")

    plt.title(
        "GPU Architecture Performance\n"
        "NVIDIA - Monster - OptiX"
    )

    plt.grid(axis="x", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "07_architecture_performance.png",
        dpi=300
    )

    plt.close()

# ==========================================
# 7. ARCHITECTURE BOXPLOT
# ==========================================

architecture_groups = []
architecture_labels = []

for architecture in architecture_summary.index:

    values = models.loc[
        models["architecture"].eq(architecture),
        TARGET
    ].dropna()

    architecture_groups.append(values)
    architecture_labels.append(architecture)

if architecture_groups:

    plt.figure(figsize=(13, 7))

    plt.boxplot(
        architecture_groups,
        tick_labels=architecture_labels,
        showmeans=True
    )

    plt.xticks(rotation=35, ha="right")

    plt.ylabel("Median Samples per Minute")

    plt.title(
        "Performance Distribution by GPU Architecture"
    )

    plt.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / "08_architecture_distribution.png",
        dpi=300
    )

    plt.close()

# ==========================================
# 8. KRUSKAL-WALLIS HYPOTHESIS TEST
# ==========================================

print("\n===== KRUSKAL-WALLIS TEST =====")

print(
    "H0: Architecture groups have "
    "identical performance distributions."
)

print(
    "H1: At least one architecture group "
    "has a different performance distribution."
)

if (
    len(architecture_groups) >= 2
    and np.unique(
        np.concatenate(architecture_groups)
    ).size > 1
):

    statistic, p_value = kruskal(
        *architecture_groups
    )

    print(f"H statistic: {statistic:.6f}")
    print(f"P-value: {p_value:.10g}")

    if p_value < 0.05:
        print("Result: Reject the null hypothesis.")
    else:
        print("Result: Fail to reject the null hypothesis.")

else:

    print("Insufficient variation or architecture groups.")

# ==========================================
# 9. HARDWARE CORRELATION ANALYSIS
# ==========================================

correlation_columns = FEATURES + [TARGET]

pearson_matrix = models[
    correlation_columns
].corr(method="pearson")

spearman_matrix = models[
    correlation_columns
].corr(method="spearman")

pearson_matrix.to_csv(
    GRAPH_DIR / "hardware_pearson_correlation.csv"
)

spearman_matrix.to_csv(
    GRAPH_DIR / "hardware_spearman_correlation.csv"
)

print("\n===== PEARSON CORRELATION =====")

print(pearson_matrix.round(3).to_string())

print("\n===== SPEARMAN CORRELATION =====")

print(spearman_matrix.round(3).to_string())

# ==========================================
# 10. CORRELATION HEATMAPS
# ==========================================

def create_heatmap(matrix, title, filename):

    plt.figure(figsize=(11, 9))

    image = plt.imshow(
        matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    plt.colorbar(image, label="Correlation")

    plt.xticks(
        range(len(matrix.columns)),
        matrix.columns,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        range(len(matrix.index)),
        matrix.index
    )

    for row in range(len(matrix.index)):

        for column in range(len(matrix.columns)):

            value = matrix.iloc[row, column]

            plt.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center"
            )

    plt.title(title)

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / filename,
        dpi=300
    )

    plt.close()


create_heatmap(
    pearson_matrix,
    "Hardware Pearson Correlation",
    "09_hardware_pearson.png"
)

create_heatmap(
    spearman_matrix,
    "Hardware Spearman Correlation",
    "10_hardware_spearman.png"
)

# ==========================================
# 11. INDIVIDUAL HARDWARE RELATIONSHIPS
# ==========================================

results = []

for index, feature in enumerate(FEATURES, start=11):

    valid = models[
        [feature, TARGET]
    ].dropna()

    if len(valid) < 3:
        continue

    if (
        valid[feature].nunique() < 2
        or valid[TARGET].nunique() < 2
    ):
        continue

    pearson_value, pearson_p = pearsonr(
        valid[feature],
        valid[TARGET]
    )

    spearman_value, spearman_p = spearmanr(
        valid[feature],
        valid[TARGET]
    )

    results.append({
        "feature": feature,
        "gpu_models": len(valid),
        "pearson_r": pearson_value,
        "pearson_p": pearson_p,
        "spearman_r": spearman_value,
        "spearman_p": spearman_p
    })

    plt.figure(figsize=(10, 6))

    plt.scatter(
        valid[feature],
        valid[TARGET],
        alpha=0.65
    )

    slope, intercept = np.polyfit(
        valid[feature],
        valid[TARGET],
        1
    )

    x_values = np.linspace(
        valid[feature].min(),
        valid[feature].max(),
        100
    )

    plt.plot(
        x_values,
        slope * x_values + intercept,
        linestyle="--"
    )

    plt.xlabel(feature.replace("_", " ").title())

    plt.ylabel("Median Samples per Minute")

    plt.title(
        f"{feature.replace('_', ' ').title()} "
        f"vs GPU Performance\n"
        f"Spearman r = {spearman_value:.3f}"
    )

    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        GRAPH_DIR / f"{index:02d}_{feature}_performance.png",
        dpi=300
    )

    plt.close()

# ==========================================
# 12. EXPORT CORRELATION RESULTS
# ==========================================

results_df = pd.DataFrame(
    results,
    columns=[
        "feature",
        "gpu_models",
        "pearson_r",
        "pearson_p",
        "spearman_r",
        "spearman_p"
    ]
)

# Holm correction for multiple feature tests.

for test in ["pearson", "spearman"]:

    p_values = results_df[f"{test}_p"].to_numpy()

    order = np.argsort(p_values)

    adjusted = np.empty(len(p_values))

    ranked = p_values[order] * (
        len(p_values) - np.arange(len(p_values))
    )

    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(ranked)
    )

    results_df[f"{test}_p_adjusted"] = adjusted

results_df = results_df.sort_values(
    "spearman_r",
    key=lambda values: values.abs(),
    ascending=False
)

results_df.to_csv(
    GRAPH_DIR / "hardware_correlation_results.csv",
    index=False
)

print("\n===== HARDWARE FEATURE RELATIONSHIPS =====")

print(results_df.round(6).to_string(index=False))

# ==========================================
# 13. COMPLETION
# ==========================================

print("\n===== ANALYSIS COMPLETE =====")

print(f"Graphs saved to: {GRAPH_DIR}")

print(
    "Results remain provisional until "
    "hardware specifications are verified."
)
