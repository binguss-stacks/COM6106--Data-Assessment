
import pandas as pd
import re
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data" / "Processed"

BENCHMARK_FILE = DATA_DIR / "gpu_benchmarks_cleaned.csv"
SPECS_FILE = DATA_DIR / "gpu_specs_cleaned.csv"

# ==========================================
# 2. LOAD BOTH DATASETS
# ==========================================

benchmarks = pd.read_csv(
    BENCHMARK_FILE,
    low_memory=False
)

specs = pd.read_csv(
    SPECS_FILE,
    low_memory=False
)

print("===== DATASET MATCHING ASSESSMENT =====")

print(f"Benchmark records: {len(benchmarks):,}")
print(f"Specification records: {len(specs):,}")

# ==========================================
# 3. NORMALISE GPU NAMES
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


benchmarks["gpu_match_key"] = benchmarks[
    "gpu_name"
].apply(normalise_gpu_name)

specs["gpu_match_key"] = specs[
    "gpu_name"
].apply(normalise_gpu_name)

# ==========================================
# 4. IDENTIFY UNIQUE AND AMBIGUOUS MATCHES
# ==========================================

key_counts = specs["gpu_match_key"].value_counts()

unique_keys = set(
    key_counts[key_counts == 1].index
)

ambiguous_keys = set(
    key_counts[key_counts > 1].index
)

benchmarks["match_status"] = "Unmatched"

benchmarks.loc[
    benchmarks["gpu_match_key"].isin(unique_keys),
    "match_status"
] = "Unique candidate"

benchmarks.loc[
    benchmarks["gpu_match_key"].isin(ambiguous_keys),
    "match_status"
] = "Ambiguous"

# ==========================================
# 5. CALCULATE MATCHING COVERAGE
# ==========================================

print("\n===== BENCHMARK MATCHING RESULTS =====")

summary = benchmarks["match_status"].value_counts()

print(summary.to_string())

matched = (
    benchmarks["match_status"] == "Unique candidate"
).sum()

coverage = matched / len(benchmarks) * 100

print(f"\nUnique candidate coverage: {coverage:.2f}%")

# ==========================================
# 6. UNIQUE GPU MODEL COVERAGE
# ==========================================

models = benchmarks[
    ["gpu_name", "gpu_match_key", "match_status"]
].drop_duplicates()

print("\n===== UNIQUE GPU MODEL RESULTS =====")

print(models["match_status"].value_counts())

# ==========================================
# 7. EXPORT MATCHING REPORTS
# ==========================================

models.to_csv(
    DATA_DIR / "gpu_matching_report.csv",
    index=False
)

unmatched = models[
    models["match_status"] == "Unmatched"
]

unmatched.to_csv(
    DATA_DIR / "unmatched_gpus.csv",
    index=False
)

ambiguous = models[
    models["match_status"] == "Ambiguous"
]

ambiguous.to_csv(
    DATA_DIR / "ambiguous_gpu_matches.csv",
    index=False
)

print("\n===== UNMATCHED GPU EXAMPLES =====")

print(unmatched.head(30).to_string(index=False))

print("\n===== AMBIGUOUS GPU EXAMPLES =====")

print(ambiguous.head(30).to_string(index=False))

print("\nMatching assessment complete.")
