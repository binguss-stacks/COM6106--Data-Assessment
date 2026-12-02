
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "Data" / "Processed"

INPUT_FILE = DATA_DIR / "gpu_benchmarks.csv"
OUTPUT_FILE = DATA_DIR / "gpu_benchmarks_cleaned.csv"

df = pd.read_csv(INPUT_FILE, low_memory=False)

original_count = len(df)

print("===== GPU DATA CLEANING =====")
print(f"Original rows: {original_count:,}")

# Remove exact duplicates
df = df.drop_duplicates()

# Standardise GPU names
df["gpu_name"] = (
    df["gpu_name"]
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
    .str.replace(
        r"^GeForce",
        "NVIDIA GeForce",
        regex=True
    )
)

# Standardise operating system names
df["operating_system"] = df["operating_system"].replace({
    "Darwin": "macOS"
})

# Convert timestamps
df["date"] = pd.to_datetime(
    df["date"],
    errors="coerce",
    utc=True,
    format="mixed"
)

# Identify GPU manufacturers
def get_manufacturer(name):

    name = name.upper()

    if any(x in name for x in ["NVIDIA", "GEFORCE", "QUADRO"]):
        return "NVIDIA"

    if any(x in name for x in ["AMD", "RADEON"]):
        return "AMD"

    if "INTEL" in name:
        return "Intel"

    if "APPLE" in name:
        return "Apple"

    return "Other"


df["manufacturer"] = df["gpu_name"].apply(
    get_manufacturer
)

# Retain single-GPU configurations
df = df[df["gpu_count"] == 1].copy()

print(f"Single-GPU rows: {len(df):,}")

# Retain one Blender version
df = df[df["blender_version"] == "4.5.0"].copy()

print(f"Blender 4.5.0 rows: {len(df):,}")

# Retain comparable rendering workloads
scenes = ["monster", "junkshop", "classroom"]

df = df[df["scene"].isin(scenes)].copy()

print(f"Selected scene rows: {len(df):,}")

# Convert throughput to numeric
df["samples_per_minute"] = pd.to_numeric(
    df["samples_per_minute"],
    errors="coerce"
)

# Remove missing, infinite or non-positive throughput
df = df[
    np.isfinite(df["samples_per_minute"])
    & (df["samples_per_minute"] > 0)
].copy()

print(f"Valid throughput rows: {len(df):,}")

# Identify potential outliers within each
# GPU, rendering scene and processing backend

group_columns = [
    "gpu_name",
    "scene",
    "device_type"
]

groups = df.groupby(
    group_columns
)["samples_per_minute"]

q1 = groups.transform(
    lambda x: x.quantile(0.25)
)

q3 = groups.transform(
    lambda x: x.quantile(0.75)
)

group_size = groups.transform("size")

iqr = q3 - q1

lower = q1 - (1.5 * iqr)
upper = q3 + (1.5 * iqr)

df["potential_outlier"] = (
    (group_size >= 20)
    & (iqr > 0)
    & (
        (df["samples_per_minute"] < lower)
        | (df["samples_per_minute"] > upper)
    )
)

# Convert throughput to samples per second
df["samples_per_second"] = (
    df["samples_per_minute"] / 60
)

# Save cleaned dataset
df.to_csv(OUTPUT_FILE, index=False)

print("\n===== CLEANING COMPLETE =====")

print(f"Original rows: {original_count:,}")
print(f"Final rows: {len(df):,}")
print(f"Excluded rows: {original_count - len(df):,}")
print(f"Potential outliers: {df['potential_outlier'].sum():,}")
print(f"Unique GPU names: {df['gpu_name'].nunique():,}")

print("\n===== MANUFACTURERS =====")
print(df["manufacturer"].value_counts())

print("\n===== RENDERING SCENES =====")
print(df["scene"].value_counts())

print("\n===== PERFORMANCE SUMMARY =====")
print(df["samples_per_minute"].describe())

print("\nOutput saved to:", OUTPUT_FILE)
