
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "Data" / "Raw" / "gpuark-gpu-specs.csv"

if not DATA_FILE.exists():
    raise FileNotFoundError(DATA_FILE)

df = pd.read_csv(DATA_FILE, low_memory=False)

print("\n===== GPU SPECIFICATIONS DATASET =====")

print(f"\nTotal records: {len(df):,}")
print(f"Total columns: {len(df.columns)}")

print("\n===== COLUMN NAMES =====")

for column in df.columns:
    print(column)

print("\n===== DATA TYPES =====")
print(df.dtypes)

print("\n===== MISSING VALUES =====")

missing = pd.DataFrame({
    "Missing": df.isnull().sum(),
    "Percentage": (df.isnull().mean() * 100).round(2)
})

print(missing.to_string())

print("\n===== DUPLICATE RECORDS =====")
print(df.duplicated().sum())

print("\n===== FIRST FIVE RECORDS =====")
print(df.head().T.to_string())

print("\nInspection complete.")
