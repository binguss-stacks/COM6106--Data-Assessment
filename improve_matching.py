
import pandas as pd
import re
from difflib import SequenceMatcher
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data" / "Processed"

SPECS_FILE = DATA_DIR / "gpu_specs_cleaned.csv"
UNMATCHED_FILE = DATA_DIR / "unmatched_gpus.csv"
BENCHMARK_FILE = DATA_DIR / "gpu_benchmarks_cleaned.csv"

OUTPUT_FILE = DATA_DIR / "suggested_gpu_matches.csv"

# ==========================================
# 2. LOAD DATASETS
# ==========================================

specs = pd.read_csv(SPECS_FILE, low_memory=False)

unmatched = pd.read_csv(UNMATCHED_FILE)

benchmarks = pd.read_csv(
    BENCHMARK_FILE,
    low_memory=False
)

benchmark_counts = benchmarks["gpu_name"].value_counts()

# ==========================================
# 3. IMPROVED NAME NORMALISATION
# ==========================================

def normalise_name(name):

    name = str(name).lower()

    name = name.replace("(r)", "")
    name = name.replace("(tm)", "")

    name = re.sub(
        r"\b(nvidia|geforce|amd|radeon|intel|graphics|gpu)\b",
        "",
        name
    )

    name = re.sub(r"[^a-z0-9]+", " ", name)

    return " ".join(name.split())


def is_mobile(name):

    return bool(
        re.search(
            r"\b(laptop|mobile|notebook)\b",
            str(name).lower()
        )
    )


def model_numbers(name):

    return re.findall(
        r"\d{3,5}",
        str(name)
    )


specs["improved_key"] = specs["gpu_name"].apply(
    normalise_name
)

specs["mobile"] = specs["gpu_name"].apply(
    is_mobile
)

# ==========================================
# 4. GENERATE MATCHING CANDIDATES
# ==========================================

results = []

for _, gpu in unmatched.iterrows():

    original_name = gpu["gpu_name"]

    key = normalise_name(original_name)

    if not key:
        continue

    mobile = is_mobile(original_name)

    numbers = model_numbers(key)

    candidates = specs[
        specs["mobile"] == mobile
    ]

    if numbers:

        candidates = candidates[
            candidates["improved_key"].apply(
                lambda name:
                all(
                    number in model_numbers(name)
                    for number in numbers
                )
            )
        ]

    matches = []

    for _, candidate in candidates.iterrows():

        score = SequenceMatcher(
            None,
            key,
            candidate["improved_key"]
        ).ratio()

        if score >= 0.65:

            matches.append({
                "benchmark_gpu": original_name,
                "benchmark_count": int(
                    benchmark_counts.get(original_name, 0)
                ),
                "candidate_gpu": candidate["gpu_name"],
                "spec_id": candidate["spec_id"],
                "architecture": candidate["architecture"],
                "gpu_cores": candidate["gpu_cores"],
                "vram_raw": candidate["vram_raw"],
                "similarity": round(score * 100, 2),
                "approved": False
            })

    matches.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    results.extend(matches[:5])

# ==========================================
# 5. SAVE RESULTS
# ==========================================

columns = [
    "benchmark_gpu",
    "benchmark_count",
    "candidate_gpu",
    "spec_id",
    "architecture",
    "gpu_cores",
    "vram_raw",
    "similarity",
    "approved"
]

results_df = pd.DataFrame(results, columns=columns)

results_df = results_df.sort_values(
    ["benchmark_count", "benchmark_gpu", "similarity"],
    ascending=[False, True, False]
)

results_df.to_csv(OUTPUT_FILE, index=False)

# ==========================================
# 6. PRINT REPORT
# ==========================================

print("\n===== IMPROVED MATCHING REPORT =====")

print(f"Unmatched GPU models: {len(unmatched):,}")

print(
    "GPU models with suggested matches:",
    results_df["benchmark_gpu"].nunique()
)

print(f"Total suggested matches: {len(results_df):,}")

print("\n===== TOP MATCHING SUGGESTIONS =====")

print(results_df.head(40).to_string(index=False))

print(f"\nSaved to: {OUTPUT_FILE}")

print("\nMatching suggestions complete.")
