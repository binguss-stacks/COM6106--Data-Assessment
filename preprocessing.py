
import json
import csv
from pathlib import Path
from collections import Counter

# ==========================================
# 1. PROJECT DIRECTORIES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "Data" / "Raw"
PROCESSED_DIR = BASE_DIR / "Data" / "Processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = next(RAW_DIR.glob("*.jsonl"), None)

if INPUT_FILE is None:
    raise FileNotFoundError("No JSONL dataset found in Data/Raw")

OUTPUT_FILE = PROCESSED_DIR / "gpu_benchmarks.csv"
LOG_FILE = PROCESSED_DIR / "processing_log.txt"

# ==========================================
# 2. CSV COLUMN DEFINITIONS
# ==========================================

FIELDS = [
    "submission_id",
    "date",
    "schema_version",
    "gpu_name",
    "device_type",
    "gpu_count",
    "blender_version",
    "scene",
    "render_time",
    "render_time_no_sync",
    "peak_memory",
    "samples_per_minute",
    "operating_system",
    "cpu_threads"
]

GPU_TYPES = {
    "CUDA",
    "OPTIX",
    "HIP",
    "METAL",
    "ONEAPI",
    "OPENCL",
    "HIPRT"
}

# ==========================================
# 3. PROCESSING COUNTERS
# ==========================================

records_processed = 0
gpu_records = 0
cpu_records = 0
skipped_records = 0

skip_reasons = Counter()
schema_versions = Counter()
gpu_models = Counter()
device_types = Counter()

# Safely retrieve dictionary values
def safe_dict(value):
    return value if isinstance(value, dict) else {}


# ==========================================
# 4. DISPLAY DATASET INFORMATION
# ==========================================

print("===== GPU DATA PREPROCESSING =====")

print("Input:", INPUT_FILE.name)

print(
    "File size:",
    round(INPUT_FILE.stat().st_size / 1024**3, 2),
    "GiB"
)

print("Processing dataset...\n")

# ==========================================
# 5. READ AND PROCESS JSONL DATASET
# ==========================================

with open(INPUT_FILE, "r", encoding="utf-8") as source, \
     open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as output:

    writer = csv.DictWriter(output, fieldnames=FIELDS)
    writer.writeheader()

    for line in source:

        records_processed += 1

        # Display processing progress
        if records_processed % 10000 == 0:
            print(
                f"Submissions: {records_processed:,} | "
                f"GPU results: {gpu_records:,} | "
                f"CPU excluded: {cpu_records:,} | "
                f"Skipped: {skipped_records:,}"
            )

        # Decode JSON record
        try:
            record = json.loads(line)

        except json.JSONDecodeError:
            skipped_records += 1
            skip_reasons["Invalid JSON"] += 1
            continue

        # Validate submission structure
        if not isinstance(record, dict):
            skipped_records += 1
            skip_reasons["Invalid submission structure"] += 1
            continue

        schema_version = str(
            record.get("schema_version", "Unknown")
        )

        schema_versions[schema_version] += 1

        benchmark_data = record.get("data", [])

        # Handle dictionary-based benchmark data
        if isinstance(benchmark_data, dict):

            if "device_info" in benchmark_data:
                benchmark_data = [benchmark_data]

            else:
                skipped_records += 1
                skip_reasons[
                    f"Unsupported dictionary: {schema_version}"
                ] += 1
                continue

        # Reject unsupported data structures
        if not isinstance(benchmark_data, list):
            skipped_records += 1
            skip_reasons[
                f"Unsupported data type: {schema_version}"
            ] += 1
            continue

        # ==========================================
        # 6. EXTRACT INDIVIDUAL BENCHMARKS
        # ==========================================

        for benchmark in benchmark_data:

            if not isinstance(benchmark, dict):
                skipped_records += 1
                skip_reasons["Invalid benchmark structure"] += 1
                continue

            device = safe_dict(
                benchmark.get("device_info")
            )

            stats = safe_dict(
                benchmark.get("stats")
            )

            system = safe_dict(
                benchmark.get("system_info")
            )

            version = safe_dict(
                benchmark.get("blender_version")
            )

            scene = safe_dict(
                benchmark.get("scene")
            )

            device_type = str(
                device.get("device_type", "")
            ).upper().strip()

            device_types[device_type] += 1

            # ==========================================
            # 7. FILTER CPU BENCHMARKS
            # ==========================================

            if device_type == "CPU":
                cpu_records += 1
                continue

            # Only retain recognised GPU backends
            if device_type not in GPU_TYPES:
                skipped_records += 1
                skip_reasons[
                    f"Unsupported device: {device_type}"
                ] += 1
                continue

            compute_devices = device.get(
                "compute_devices", []
            )

            if not isinstance(compute_devices, list):
                skipped_records += 1
                skip_reasons["Invalid compute devices"] += 1
                continue

            # Extract actual GPU processing devices
            gpu_devices = [
                item for item in compute_devices

                if isinstance(item, dict)

                and str(
                    item.get("type", "")
                ).upper().strip() == device_type

                and item.get("name")
            ]

            # Reject records without GPU information
            if not gpu_devices:
                skipped_records += 1
                skip_reasons["Missing GPU information"] += 1
                continue

            gpu_names = sorted({
                str(item["name"]).strip()
                for item in gpu_devices
            })

            gpu_name = " + ".join(gpu_names)

            # ==========================================
            # 8. EXTRACT PERFORMANCE DATA
            # ==========================================

            render_time = stats.get("total_render_time")

            render_time_no_sync = stats.get(
                "render_time_no_sync"
            )

            peak_memory = stats.get(
                "device_peak_memory"
            )

            samples_per_minute = stats.get(
                "samples_per_minute"
            )

            # Some benchmark versions may use another key
            if samples_per_minute is None:
                samples_per_minute = stats.get(
                    "samples_per_minute_score"
                )

            # ==========================================
            # 9. WRITE CLEANED RECORD TO CSV
            # ==========================================

            writer.writerow({

                "submission_id": record.get("id"),

                "date": benchmark.get("timestamp")
                or record.get("created_at"),

                "schema_version": schema_version,

                "gpu_name": gpu_name,

                "device_type": device_type,

                "gpu_count": len(gpu_devices),

                "blender_version": version.get("version")
                or version.get("label"),

                "scene": scene.get("label"),

                "render_time": render_time,

                "render_time_no_sync": render_time_no_sync,

                "peak_memory": peak_memory,

                "samples_per_minute": samples_per_minute,

                "operating_system": system.get("system"),

                "cpu_threads": system.get("num_cpu_threads")
            })

            gpu_records += 1
            gpu_models[gpu_name] += 1

# ==========================================
# 10. GENERATE PROCESSING REPORT
# ==========================================

report = [
    "===== PROCESSING COMPLETE =====",
    "",
    f"Input file: {INPUT_FILE.name}",
    f"Submissions processed: {records_processed:,}",
    f"GPU results extracted: {gpu_records:,}",
    f"CPU results excluded: {cpu_records:,}",
    f"Entries skipped: {skipped_records:,}",
    f"Unique GPU configurations: {len(gpu_models):,}",
    "",
    "===== SCHEMA VERSIONS ====="
]

for schema, count in schema_versions.most_common():
    report.append(f"{schema}: {count:,}")

report.append("\n===== DEVICE TYPES =====")

for device, count in device_types.most_common():
    report.append(f"{device}: {count:,}")

report.append("\n===== SKIPPED RECORD REASONS =====")

for reason, count in skip_reasons.most_common():
    report.append(f"{reason}: {count:,}")

report.append("\n===== TOP 20 GPU CONFIGURATIONS =====")

for gpu, count in gpu_models.most_common(20):
    report.append(f"{gpu}: {count:,}")

report.append("\n===== OUTPUT FILES =====")

report.append(f"CSV: {OUTPUT_FILE}")
report.append(f"Log: {LOG_FILE}")

# Display report in terminal
report_text = "\n".join(report)

print("\n" + report_text)

# Save report to text file
with open(LOG_FILE, "w", encoding="utf-8") as log:
    log.write(report_text)
