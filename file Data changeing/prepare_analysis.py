
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data" / "Processed"

INPUT_FILE = DATA_DIR / "gpu_benchmarks_matched.csv"
VALIDATION_FILE = DATA_DIR / "hardware_validation.csv"
OUTPUT_FILE = DATA_DIR / "gpu_analysis_ready.csv"

df = pd.read_csv(INPUT_FILE, low_memory=False)
review = pd.read_csv(VALIDATION_FILE)

original_rows = len(df)

# ==========================================
# 2. RETAIN GPU MATCHING CANDIDATES
# ==========================================

df["validation_status"] = "Provisional"

approved = review[
    review["approved"].astype(str)
    .str.strip().str.lower().eq("true")
][["gpu_name", "spec_id"]].drop_duplicates()

approved["verified"] = True

df = df.merge(
    approved,
    on=["gpu_name", "spec_id"],
    how="left",
    validate="many_to_one"
)

df.loc[
    df["verified"].eq(True),
    "validation_status"
] = "Verified"

df = df.drop(columns=["verified"])

approved_rows = (
    df["validation_status"] == "Verified"
).sum()

print(f"Verified records: {approved_rows:,}")
print(f"Total candidate records: {len(df):,}")

# ==========================================
# 3. STANDARDISE VRAM
# ==========================================

df["vram_gb"] = pd.to_numeric(
    df["vram_raw"],
    errors="coerce"
)

legacy_models = [
    "NVIDIA GeForce GTX 750",
    "NVIDIA GeForce GT 650M",
    "NVIDIA GeForce GT 740"
]

legacy_mask = (
    df["gpu_name"].isin(legacy_models)
    & df["vram_raw"].eq(1024)
)

# Provisional conversion from MB to GB.

df.loc[legacy_mask, "vram_gb"] = (
    df.loc[legacy_mask, "vram_raw"] / 1024
)

vram_conversions = int(legacy_mask.sum())

# Exclude uncertain memory specifications
# until separately verified.

uncertain_memory = [
    "NVIDIA B200",
    "NVIDIA H200 NVL"
]

df.loc[
    df["gpu_name"].isin(uncertain_memory),
    "vram_gb"
] = np.nan

df.loc[
    (df["vram_gb"] <= 0)
    | (df["vram_gb"] > 192),
    "vram_gb"
] = np.nan

# ==========================================
# 4. VALIDATE HARDWARE FEATURES
# ==========================================

features = [
    "gpu_cores",
    "vram_gb",
    "bandwidth_gbs",
    "boost_clock",
    "tdp_watts",
    "fp32_performance"
]

for column in features:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

    df[column] = df[column].replace(
        [np.inf, -np.inf],
        np.nan
    )

    df.loc[df[column] <= 0, column] = np.nan

# ==========================================
# 5. CREATE HARDWARE GROUP IDENTIFIER
# ==========================================

# Different benchmark names can refer
# to the same hardware specification.
# This identifier helps prevent data leakage.

df["hardware_group"] = df["spec_id"].astype(int)

# ==========================================
# 6. VALIDATE PERFORMANCE METRIC
# ==========================================

df["samples_per_minute"] = pd.to_numeric(
    df["samples_per_minute"],
    errors="coerce"
)

df = df[
    np.isfinite(df["samples_per_minute"])
    & (df["samples_per_minute"] > 0)
].copy()

# ==========================================
# 7. IDENTIFY ML ELIGIBILITY
# ==========================================

required_features = [
    "architecture",
    "gpu_cores",
    "vram_gb",
    "bandwidth_gbs"
]

df["ml_eligible"] = (
    df[required_features]
    .notna()
    .all(axis=1)
)

# ==========================================
# 8. SAVE ANALYSIS DATASET
# ==========================================

df.to_csv(OUTPUT_FILE, index=False)

# ==========================================
# 9. GENERATE FINAL REPORT
# ==========================================

eligible = df[df["ml_eligible"]]

print("\n===== ANALYSIS PREPARATION REPORT =====")

print(f"Original candidate records: {original_rows:,}")
print(f"Manually verified records: {approved_rows:,}")
print(f"Final analysis records: {len(df):,}")

print(
    f"Removed invalid records: "
    f"{original_rows - len(df):,}"
)

print(
    f"Unique GPU names: "
    f"{df['gpu_name'].nunique():,}"
)

print(
    f"Unique hardware groups: "
    f"{df['hardware_group'].nunique():,}"
)

print(f"VRAM conversions: {vram_conversions:,}")

# ==========================================
# 10. VALIDATION STATUS
# ==========================================

print("\n===== VALIDATION STATUS =====")

print(
    df["validation_status"]
    .value_counts()
    .to_string()
)

# ==========================================
# 11. MACHINE LEARNING ELIGIBILITY
# ==========================================

print("\n===== MACHINE LEARNING ELIGIBILITY =====")

print(f"Eligible records: {len(eligible):,}")

print(
    f"Eligible hardware groups: "
    f"{eligible['hardware_group'].nunique():,}"
)

print(
    f"Excluded from ML: "
    f"{len(df) - len(eligible):,}"
)

eligibility_percentage = (
    len(eligible) / len(df) * 100
    if len(df) > 0 else 0
)

print(
    f"ML eligibility percentage: "
    f"{eligibility_percentage:.2f}%"
)

# ==========================================
# 12. HARDWARE SUMMARY
# ==========================================

print("\n===== HARDWARE SUMMARY =====")

print(
    df[features]
    .describe()
    .to_string()
)

# ==========================================
# 13. MISSING VALUES
# ==========================================

print("\n===== MISSING VALUES =====")

print(
    df[features]
    .isna()
    .sum()
    .to_string()
)

# ==========================================
# 14. MANUFACTURER DISTRIBUTION
# ==========================================

print("\n===== MANUFACTURER DISTRIBUTION =====")

print(
    df["manufacturer"]
    .value_counts()
    .to_string()
)

# ==========================================
# 15. ARCHITECTURE DISTRIBUTION
# ==========================================

print("\n===== ARCHITECTURE DISTRIBUTION =====")

print(
    df["architecture"]
    .value_counts()
    .to_string()
)

# ==========================================
# 16. COMPLETION
# ==========================================

print(f"\nSaved to: {OUTPUT_FILE}")

print("\nAnalysis preparation complete.")
