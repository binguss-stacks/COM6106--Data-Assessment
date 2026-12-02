import json
from pathlib import Path

# Locate the raw dataset
raw_folder = Path(__file__).resolve().parent / "Data" / "Raw"
file_path = next(raw_folder.glob("*.jsonl"))

# Display dataset information
print("===== DATASET INFORMATION =====")
print("File name:", file_path.name)
print("File size:", round(file_path.stat().st_size / 1024**3, 2), "GiB")

# Read the first benchmark record
with open(file_path, "r", encoding="utf-8") as file:
    first_record = json.loads(file.readline())

# Display the record
print("\n===== FIRST BENCHMARK RECORD =====")
print(json.dumps(first_record, indent=4))

# Display available fields
print("\n===== AVAILABLE FIELDS =====")

for key in first_record:
    print(key)