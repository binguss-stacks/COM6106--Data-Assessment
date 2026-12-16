
import pandas as pd
import re
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data" / "Processed"

benchmarks = pd.read_csv(
    DATA_DIR / "gpu_benchmarks_cleaned.csv",
    low_memory=False
)

specs = pd.read_csv(
    DATA_DIR / "gpu_specs_cleaned.csv",
    low_memory=False
)

# ==========================================
# 2. STANDARDISE GPU NAMES
# ==========================================

def normalise_gpu_name(name):

    if pd.isna(name):
        return None

    name = str(name).lower()

    name = name.replace("(r)", "")
    name = name.replace("(tm)", "")

    name = re.sub(
        r"\b(geforce|radeon)\b",
        "",
        name
    )

    name = re.sub(
        r"\b(laptop|notebook|mobile)\b",
        "mobile",
        name
    )

    name = re.sub(
        r"\b(graphics|gpu)\b",
        "",
        name
    )

    name = re.sub(
        r"[^a-z0-9]+",
        " ",
        name
    )

    return " ".join(name.split())


benchmarks["gpu_match_key"] = benchmarks[
    "gpu_name"
].apply(normalise_gpu_name)

specs["gpu_match_key"] = specs[
    "gpu_name"
].apply(normalise_gpu_name)

# ==========================================
# 3. EXCLUDE GENERIC IDENTIFIERS
# ==========================================

generic_names = {
    "",
    "amd",
    "intel",
    "nvidia",
    "apple"
}

specs = specs.dropna(subset=["gpu_match_key"])

specs = specs[
    ~specs["gpu_match_key"].isin(generic_names)
].copy()

# ==========================================
# 4. IDENTIFY UNIQUE SPECIFICATIONS
# ==========================================

key_counts = specs["gpu_match_key"].value_counts()

unique_keys = key_counts[
    key_counts == 1
].index

unique_specs = specs[
    specs["gpu_match_key"].isin(unique_keys)
].copy()

# Preserve original specification name
# and board manufacturer.

unique_specs = unique_specs.rename(columns={
    "gpu_name": "spec_gpu_name",
    "manufacturer": "board_manufacturer"
})

# ==========================================
# 5. MERGE DATASETS
# ==========================================

original_rows = len(benchmarks)

merged = benchmarks.merge(
    unique_specs,
    on="gpu_match_key",
    how="left",
    validate="many_to_one",
    indicator=True,
    suffixes=("", "_spec")
)

merged["match_status"] = merged["_merge"].map({
    "both": "Unique candidate",
    "left_only": "Unmatched",
    "right_only": "Unused specification"
}).astype(str)

merged = merged.drop(columns=["_merge"])

# ==========================================
# 6. VALIDATE MERGED DATASET
# ==========================================

assert len(merged) == original_rows, (
    "Benchmark row count changed during merge!"
)

matched = merged[
    merged["match_status"] == "Unique candidate"
].copy()

unmatched = merged[
    merged["match_status"] == "Unmatched"
].copy()

coverage = len(matched) / original_rows * 100

# ==========================================
# 7. EXPORT DATASETS
# ==========================================

merged.to_csv(
    DATA_DIR / "gpu_benchmarks_merged.csv",
    index=False
)

matched.to_csv(
    DATA_DIR / "gpu_benchmarks_matched.csv",
    index=False
)

unmatched[
    ["gpu_name", "gpu_match_key"]
].drop_duplicates().to_csv(
    DATA_DIR / "remaining_unmatched_gpus.csv",
    index=False
)

# ==========================================
# 8. EXPORT MODEL VALIDATION REPORT
# ==========================================

review_columns = [
    "gpu_name",
    "spec_gpu_name",
    "spec_id",
    "architecture",
    "gpu_cores",
    "vram_raw",
    "bandwidth_gbs",
    "tdp_watts"
]

review = matched[
    review_columns
].drop_duplicates()

review.to_csv(
    DATA_DIR / "gpu_match_validation.csv",
    index=False
)

# ==========================================
# 9. DISPLAY MERGING RESULTS
# ==========================================

print("\n===== FINAL MERGING REPORT =====")

print(f"Original benchmarks: {original_rows:,}")
print(f"Merged records: {len(merged):,}")
print(f"Unique candidates: {len(matched):,}")
print(f"Unmatched records: {len(unmatched):,}")
print(f"Candidate coverage: {coverage:.2f}%")

print(
    f"Matched GPU models: "
    f"{matched['gpu_name'].nunique():,}"
)

print("\n===== ARCHITECTURE DISTRIBUTION =====")

print(
    matched["architecture"]
    .value_counts()
    .to_string()
)

print("\n===== MISSING HARDWARE SPECIFICATIONS =====")

hardware_columns = [
    "architecture",
    "gpu_cores",
    "vram_raw",
    "bandwidth_gbs",
    "boost_clock",
    "tdp_watts"
]

print(
    matched[hardware_columns]
    .isnull()
    .sum()
    .to_string()
)

print("\n===== VRAM UNIT INSPECTION =====")

print(
    review[
        ["gpu_name", "vram_raw"]
    ].head(40).to_string(index=False)
)

print("\n===== VALIDATION =====")

print("Original benchmark row count preserved.")

print("\nDataset merging complete.")
