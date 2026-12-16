
import pandas as pd
import numpy as np
import re
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR / "Data" / "Raw"
    / "gpuark-gpu-specs.csv"
)

OUTPUT_DIR = BASE_DIR / "Data" / "Processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "gpu_specs_cleaned.csv"

REPORT_FILE = OUTPUT_DIR / "specs_cleaning_report.txt"

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("Loading GPU specifications...")

df = pd.read_csv(INPUT_FILE, low_memory=False)

original_rows = len(df)

print(f"Original records: {original_rows:,}")

# ==========================================
# 3. SELECT RELEVANT COLUMNS
# ==========================================

columns = [
    "id",
    "name",
    "vendor",
    "manufacturer",
    "arch_name",
    "card_release_date",
    "proc_process_size",
    "cores",
    "tensor_cores",
    "rt_cores",
    "base_clock",
    "boost_clock",
    "memory_clock",
    "ram",
    "ram_type",
    "bus_width",
    "ram_bandwidth",
    "fp32_performance",
    "tdp",
    "is_retail_board"
]

df = df[columns].copy()

# ==========================================
# 4. RENAME COLUMNS
# ==========================================

df = df.rename(columns={
    "id": "spec_id",
    "name": "gpu_name",
    "arch_name": "architecture",
    "card_release_date": "release_date",
    "proc_process_size": "process_nm",
    "cores": "gpu_cores",
    "ram": "vram_raw",
    "ram_type": "memory_type",
    "bus_width": "memory_bus_width",
    "ram_bandwidth": "bandwidth_gbs",
    "tdp": "tdp_watts"
})

# ==========================================
# 5. HANDLE MISSING VALUES
# ==========================================

df = df.replace(
    r"(?i)^\s*(unknown|n/a|none|null|-|)\s*$",
    np.nan,
    regex=True
)

# ==========================================
# 6. NORMALISE GPU MODEL NAMES
# ==========================================

def normalise_gpu_name(name):

    if pd.isna(name):
        return None

    name = str(name).lower()

    name = name.replace("(r)", "")
    name = name.replace("(tm)", "")

    name = re.sub(
        r"\b(nvidia|geforce|amd|radeon|intel)\b",
        "",
        name
    )

    name = re.sub(r"[^a-z0-9]+", " ", name)

    return " ".join(name.split())


df["gpu_match_key"] = df["gpu_name"].apply(
    normalise_gpu_name
)

# ==========================================
# 7. CONVERT NUMERICAL UNITS
# ==========================================

def convert_bandwidth(value):

    if pd.isna(value):
        return np.nan

    value = str(value).strip().upper()

    match = re.fullmatch(
        r"(\d+(?:\.\d+)?)\s*(TB/S|GB/S|MB/S)",
        value
    )

    if not match:
        return np.nan

    number = float(match.group(1))
    unit = match.group(2)

    if unit == "TB/S":
        return number * 1000

    if unit == "MB/S":
        return number / 1000

    return number


def extract_unit(value, unit):

    if pd.isna(value):
        return np.nan

    match = re.fullmatch(
        rf"\s*(\d+(?:\.\d+)?)\s*{unit}\s*",
        str(value),
        flags=re.IGNORECASE
    )

    if not match:
        return np.nan

    return float(match.group(1))


df["bandwidth_gbs"] = df["bandwidth_gbs"].apply(
    convert_bandwidth
)

df["tdp_watts"] = df["tdp_watts"].apply(
    lambda value: extract_unit(value, "W")
)

df["process_nm"] = df["process_nm"].apply(
    lambda value: extract_unit(value, "nm")
)

# ==========================================
# 8. VALIDATE NUMERICAL ATTRIBUTES
# ==========================================

numeric_columns = [
    "gpu_cores",
    "tensor_cores",
    "rt_cores",
    "base_clock",
    "boost_clock",
    "memory_clock",
    "vram_raw",
    "memory_bus_width",
    "bandwidth_gbs",
    "fp32_performance",
    "tdp_watts",
    "process_nm"
]

for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

    df[column] = df[column].replace(
        [np.inf, -np.inf],
        np.nan
    )

    df.loc[df[column] < 0, column] = np.nan

# ==========================================
# 9. RELEASE DATE PROCESSING
# ==========================================

df["release_date"] = pd.to_datetime(
    df["release_date"],
    errors="coerce",
    format="mixed"
)

df["release_year"] = df["release_date"].dt.year

# ==========================================
# 10. VRAM UNIT INSPECTION
# ==========================================

# Preserve original VRAM values until their
# units have been verified.

vram_examples = df[
    df["gpu_name"].str.contains(
        r"RTX 4090|RTX 5090|RTX 3060|RX 7900",
        case=False,
        na=False
    )
][["gpu_name", "vram_raw"]]

# ==========================================
# 11. REMOVE INVALID RECORDS
# ==========================================

df = df.dropna(subset=["gpu_name", "gpu_match_key"])

df = df[df["gpu_match_key"].str.strip() != ""]

df = df.drop_duplicates()

# ==========================================
# 12. IDENTIFY AMBIGUOUS GPU MATCHES
# ==========================================

duplicate_keys = df[
    df.duplicated(
        subset=["gpu_match_key"],
        keep=False
    )
]

duplicate_keys.to_csv(
    OUTPUT_DIR / "ambiguous_gpu_specs.csv",
    index=False
)

# ==========================================
# 13. SAVE CLEANED DATASET
# ==========================================

df.to_csv(OUTPUT_FILE, index=False)

# ==========================================
# 14. GENERATE CLEANING REPORT
# ==========================================

missing = pd.DataFrame({
    "Missing": df.isnull().sum(),
    "Percentage": (
        df.isnull().mean() * 100
    ).round(2)
})

report = f"""
===== GPU SPECIFICATIONS CLEANING REPORT =====

Original records: {original_rows:,}
Cleaned records: {len(df):,}
Removed records: {original_rows - len(df):,}
Total columns: {len(df.columns)}
Unique GPU match keys: {df["gpu_match_key"].nunique():,}
Records with ambiguous keys: {len(duplicate_keys):,}

===== MISSING VALUES =====

{missing.to_string()}

===== ARCHITECTURE DISTRIBUTION =====

{df["architecture"].value_counts().to_string()}

===== MANUFACTURER DISTRIBUTION =====

{df["manufacturer"].value_counts().head(20).to_string()}

===== VRAM UNIT EXAMPLES =====

{vram_examples.head(40).to_string(index=False)}

===== NUMERICAL SUMMARY =====

{df[numeric_columns].describe().to_string()}

Saved dataset: {OUTPUT_FILE}
"""

REPORT_FILE.write_text(report, encoding="utf-8")

print(report)

print("\nGPU specifications cleaning complete.")
