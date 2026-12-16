
import pandas as pd
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data" / "Processed"

INPUT_FILE = DATA_DIR / "gpu_benchmarks_matched.csv"

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("===== MERGED DATASET VALIDATION =====")

print(f"\nBenchmark records: {len(df):,}")
print(f"Unique GPU models: {df['gpu_name'].nunique():,}")

# ==========================================
# 2. VALIDATE GPU SPECIFICATION MATCHES
# ==========================================

models = df[
    [
        "gpu_name",
        "spec_gpu_name",
        "spec_id",
        "manufacturer",
        "architecture",
        "release_year",
        "gpu_cores",
        "vram_raw",
        "bandwidth_gbs",
        "boost_clock",
        "tdp_watts"
    ]
].drop_duplicates()

print("\n===== GPU MODEL MATCHES =====")

print(
    models[
        ["gpu_name", "spec_gpu_name", "architecture"]
    ].to_string(index=False)
)

# ==========================================
# 3. INSPECT VRAM VALUES
# ==========================================

print("\n===== UNIQUE VRAM VALUES =====")

print(
    models["vram_raw"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\n===== VRAM VALUES REQUIRING REVIEW =====")

vram_review = models[
    models["vram_raw"].isna()
    | (models["vram_raw"] <= 0)
    | (models["vram_raw"] > 64)
]

print(
    vram_review[
        ["gpu_name", "spec_gpu_name", "vram_raw"]
    ].to_string(index=False)
)

# ==========================================
# 4. MANUFACTURER REPRESENTATION
# ==========================================

original = pd.read_csv(
    DATA_DIR / "gpu_benchmarks_cleaned.csv",
    low_memory=False
)

coverage = pd.DataFrame({
    "original_records":
        original["manufacturer"].value_counts(),

    "matched_records":
        df["manufacturer"].value_counts()
}).fillna(0)

coverage["coverage_percentage"] = (
    coverage["matched_records"]
    / coverage["original_records"]
    * 100
).round(2)

print("\n===== MANUFACTURER MATCHING COVERAGE =====")

print(coverage.to_string())

# ==========================================
# 5. ARCHITECTURE REPRESENTATION
# ==========================================

architecture_summary = df.groupby(
    "architecture"
).agg(
    benchmark_count=("gpu_name", "size"),
    unique_models=("gpu_name", "nunique"),
    median_performance=("samples_per_minute", "median")
)

print("\n===== ARCHITECTURE SUMMARY =====")

print(architecture_summary.to_string())

# ==========================================
# 6. MISSING HARDWARE VALUES
# ==========================================

hardware_columns = [
    "architecture",
    "gpu_cores",
    "vram_raw",
    "bandwidth_gbs",
    "boost_clock",
    "tdp_watts"
]

print("\n===== MISSING HARDWARE VALUES =====")

print(df[hardware_columns].isna().sum())

# ==========================================
# 7. EXPORT VALIDATION REPORTS
# ==========================================

models["approved"] = False

models.to_csv(
    DATA_DIR / "hardware_validation.csv",
    index=False
)

vram_review.to_csv(
    DATA_DIR / "vram_review.csv",
    index=False
)

coverage.to_csv(
    DATA_DIR / "manufacturer_coverage.csv"
)

architecture_summary.to_csv(
    DATA_DIR / "architecture_summary.csv"
)

print("\nValidation reports saved.")
print("Merged dataset inspection complete.")
