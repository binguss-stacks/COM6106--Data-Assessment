
from datasets import load_dataset
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "Data" / "Raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "gpuark-gpu-specs.csv"

print("Downloading GPU specifications...")

dataset = load_dataset(
    "Intelion/gpuark-gpu-dataset",
    "gpu_specs"
)

print("\nAvailable dataset splits:")
print(dataset)

split = "train" if "train" in dataset else next(iter(dataset))

df = dataset[split].to_pandas()

df.to_csv(OUTPUT_FILE, index=False)

print("\nDownload complete!")

print(f"Records: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print(f"Saved to: {OUTPUT_FILE}")

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head().to_string())
