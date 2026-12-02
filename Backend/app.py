
from flask import Flask, jsonify, request, send_from_directory
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT DIRECTORIES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

FRONTEND_DIR = BASE_DIR / "Frontend"

DATA_FILE = (
    BASE_DIR / "Data" / "Processed"
    / "gpu_benchmarks_cleaned.csv"
)

# ==========================================
# 2. INITIALISE FLASK
# ==========================================

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path="/static"
)

# ==========================================
# 3. LOAD GPU DATASET
# ==========================================

print("Loading GPU benchmark dataset...")

df = pd.read_csv(DATA_FILE, low_memory=False)

print(f"Loaded {len(df):,} benchmark results")

METRIC = "samples_per_minute"

# ==========================================
# 4. SERVE HTML DASHBOARD
# ==========================================

@app.route("/")
def home():
    return send_from_directory(
        FRONTEND_DIR,
        "index.html"
    )


# ==========================================
# 5. DATASET OVERVIEW API
# ==========================================

@app.route("/api/overview")
def overview():

    return jsonify({
        "total_benchmarks": len(df),

        "unique_gpus": int(
            df["gpu_name"].nunique()
        ),

        "manufacturers": int(
            df["manufacturer"].nunique()
        ),

        "rendering_scenes": int(
            df["scene"].nunique()
        ),

        "median_performance": float(
            df[METRIC].median()
        ),

        "mean_performance": float(
            df[METRIC].mean()
        ),

        "potential_outliers": int(
            df["potential_outlier"].sum()
        ),

        "blender_version": "4.5.0"
    })


# ==========================================
# 6. DASHBOARD FILTER OPTIONS
# ==========================================

@app.route("/api/filters")
def filters():

    return jsonify({
        "manufacturers": sorted(
            df["manufacturer"].unique().tolist()
        ),

        "scenes": sorted(
            df["scene"].unique().tolist()
        ),

        "backends": sorted(
            df["device_type"].unique().tolist()
        ),

        "gpu_names": sorted(
            df["gpu_name"].unique().tolist()
        )
    })


# ==========================================
# 7. FILTER GPU BENCHMARK DATA
# ==========================================

def filter_data():

    filtered = df.copy()

    manufacturer = request.args.get(
        "manufacturer", "All"
    )

    scene = request.args.get(
        "scene", "monster"
    )

    backend = request.args.get(
        "backend", "OPTIX"
    )

    include_outliers = request.args.get(
        "outliers", "true"
    ).lower() == "true"

    if manufacturer != "All":

        filtered = filtered[
            filtered["manufacturer"] == manufacturer
        ]

    if scene != "All":

        filtered = filtered[
            filtered["scene"] == scene
        ]

    if backend != "All":

        filtered = filtered[
            filtered["device_type"] == backend
        ]

    if not include_outliers:

        filtered = filtered[
            filtered["potential_outlier"] == False
        ]

    return filtered


# ==========================================
# 8. GPU PERFORMANCE RANKING API
# ==========================================

@app.route("/api/performance")
def performance():

    filtered = filter_data()

    minimum = request.args.get(
        "minimum", default=30, type=int
    )

    minimum = max(1, minimum)

    metric = request.args.get(
        "metric", "median"
    )

    if metric not in ["median", "mean"]:
        return jsonify({
            "error": "Invalid statistical metric"
        }), 400

    summary = filtered.groupby("gpu_name")[METRIC].agg(
        median="median",
        mean="mean",
        count="count",
        std="std"
    ).reset_index()

    summary = summary[
        summary["count"] >= minimum
    ]

    summary = summary.sort_values(
        metric,
        ascending=False
    ).head(30)

    # Convert missing standard deviations to JSON null
    summary = summary.astype(object).where(
        pd.notna(summary), None
    )

    return jsonify(
        summary.to_dict(orient="records")
    )


# ==========================================
# 9. MANUFACTURER DISTRIBUTION API
# ==========================================

@app.route("/api/manufacturers")
def manufacturers():

    summary = (
        df["manufacturer"]
        .value_counts()
        .rename_axis("manufacturer")
        .reset_index(name="count")
    )

    return jsonify(
        summary.to_dict(orient="records")
    )


# ==========================================
# 10. RENDERING WORKLOAD API
# ==========================================

@app.route("/api/workloads")
def workloads():

    summary = df.groupby("scene")[METRIC].agg(
        median="median",
        mean="mean",
        count="count"
    ).reset_index()

    return jsonify(
        summary.to_dict(orient="records")
    )


# ==========================================
# 11. CORRELATION API
# ==========================================

@app.route("/api/correlation")
def correlation():

    filtered = filter_data()

    columns = [
        "render_time",
        "render_time_no_sync",
        "peak_memory",
        "samples_per_minute",
        "cpu_threads"
    ]

    matrix = filtered[columns].corr(
        method="spearman"
    )

    matrix = matrix.astype(object).where(
        pd.notna(matrix), None
    )

    return jsonify({
        "labels": columns,
        "values": matrix.values.tolist()
    })


# ==========================================
# 12. START LOCAL WEB SERVER
# ==========================================

if __name__ == "__main__":

    print("\n===== GPU ANALYTICS SERVER =====")
    print("Server: http://127.0.0.1:5000")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
