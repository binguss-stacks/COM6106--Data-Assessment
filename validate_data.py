
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = (
    BASE_DIR / "Data" / "Processed" / "gpu_benchmarks.csv"
)

print("===== DATASET VALIDATION =====")

df = pd.read_csv(DATA_FILE, low_memory=False)

print("\n===== DATASET SIZE =====")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n===== FIRST FIVE ROWS =====")
print(df.head().to_string())

print("\n===== DATA TYPES =====")
print(df.dtypes)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== MISSING VALUES (%) =====")
print((df.isnull().mean() * 100).round(2))

print("\n===== DUPLICATE ROWS =====")
print(df.duplicated().sum())

print("\n===== BLENDER VERSIONS =====")
print(df["blender_version"].value_counts().head(30))

print("\n===== RENDERING SCENES =====")
print(df["scene"].value_counts())

print("\n===== GPU COUNTS =====")
print(df["gpu_count"].value_counts())

print("\n===== OPERATING SYSTEMS =====")
print(df["operating_system"].value_counts())

print("\n===== PERFORMANCE STATISTICS =====")

performance_columns = [
    "render_time",
    "render_time_no_sync",
    "peak_memory",
    "samples_per_minute"
]

print(df[performance_columns].describe())

print("\n===== VALIDATION COMPLETE =====")
