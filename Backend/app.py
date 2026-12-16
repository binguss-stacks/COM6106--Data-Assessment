
from flask import Flask, jsonify, request, send_from_directory
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

# ==========================================
# 1. PROJECT DIRECTORIES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

FRONTEND_DIR = BASE_DIR / "Frontend"
DATA_DIR = BASE_DIR / "Data" / "Processed"
GRAPH_DIR = BASE_DIR / "Data" / "Graphs"
MODEL_DIR = BASE_DIR / "Data" / "Models"

DATA_FILE = DATA_DIR / "gpu_benchmarks_cleaned.csv"

MODEL_FILE = MODEL_DIR / "gpu_performance_model.joblib"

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
# 4. LOAD MACHINE LEARNING MODEL
# ==========================================

model_package = None
prediction_model = None
model_features = []

if MODEL_FILE.exists():

    try:

        model_package = joblib.load(MODEL_FILE)

        prediction_model = model_package["model"]

        model_features = model_package["features"]

        print(
            f"Loaded machine learning model: "
            f"{model_package['model_name']}"
        )

    except Exception as error:

        print(f"Model loading failed: {error}")

        model_package = None
        prediction_model = None

else:

    print("Warning: Machine learning model not found.")

# ==========================================
# 5. JSON DATA HELPERS
# ==========================================

def dataframe_records(dataframe):

    dataframe = dataframe.replace(
        [np.inf, -np.inf],
        np.nan
    )

    dataframe = dataframe.astype(object).where(
        pd.notna(dataframe),
        None
    )

    return dataframe.to_dict(orient="records")


def csv_response(filename):

    file_path = GRAPH_DIR / filename

    if not file_path.exists():

        return jsonify({
            "error": f"Analysis file not found: {filename}"
        }), 404

    try:

        data = pd.read_csv(file_path)

        return jsonify(
            dataframe_records(data)
        )

    except Exception as error:

        app.logger.error(str(error))

        return jsonify({
            "error": "Unable to load analysis results."
        }), 500

# ==========================================
# 6. SERVE HTML DASHBOARD
# ==========================================

@app.route("/")
def home():

    return send_from_directory(
        FRONTEND_DIR,
        "index.html"
    )

# ==========================================
# 7. DATASET OVERVIEW API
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
# 8. DASHBOARD FILTER OPTIONS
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
# 9. FILTER GPU BENCHMARK DATA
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
# 10. GPU PERFORMANCE RANKING API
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

    return jsonify(
        dataframe_records(summary)
    )

# ==========================================
# 11. MANUFACTURER DISTRIBUTION API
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
        dataframe_records(summary)
    )

# ==========================================
# 12. RENDERING WORKLOAD API
# ==========================================

@app.route("/api/workloads")
def workloads():

    summary = df.groupby("scene")[METRIC].agg(
        median="median",
        mean="mean",
        count="count"
    ).reset_index()

    return jsonify(
        dataframe_records(summary)
    )

# ==========================================
# 13. BENCHMARK CORRELATION API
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
# 14. GPU ARCHITECTURE API
# ==========================================

@app.route("/api/architecture")
def architecture():

    return csv_response(
        "architecture_performance.csv"
    )

# ==========================================
# 15. HARDWARE CORRELATION API
# ==========================================

@app.route("/api/hardware-correlation")
def hardware_correlation():

    method = request.args.get(
        "method", "spearman"
    ).lower()

    if method not in ["pearson", "spearman"]:

        return jsonify({
            "error": "Invalid correlation method."
        }), 400

    filename = (
        f"hardware_{method}_correlation.csv"
    )

    file_path = GRAPH_DIR / filename

    if not file_path.exists():

        return jsonify({
            "error": "Correlation file not found."
        }), 404

    try:

        matrix = pd.read_csv(
            file_path,
            index_col=0
        )

        matrix = matrix.replace(
            [np.inf, -np.inf],
            np.nan
        )

        matrix = matrix.astype(object).where(
            pd.notna(matrix),
            None
        )

        return jsonify({

            "method": method,

            "labels": matrix.columns.tolist(),

            "values": matrix.values.tolist(),

            "manufacturer": "NVIDIA",

            "scene": "monster",

            "backend": "OPTIX"
        })

    except Exception as error:

        app.logger.error(str(error))

        return jsonify({
            "error": "Unable to load correlation data."
        }), 500

# ==========================================
# 16. MACHINE LEARNING RESULTS API
# ==========================================

@app.route("/api/model-results")
def model_results():

    return csv_response(
        "ml_model_results.csv"
    )

# ==========================================
# 17. FEATURE IMPORTANCE API
# ==========================================

@app.route("/api/feature-importance")
def feature_importance():

    return csv_response(
        "ml_feature_importance.csv"
    )

# ==========================================
# 18. ACTUAL VS PREDICTED API
# ==========================================

@app.route("/api/predictions")
def predictions():

    return csv_response(
        "ml_predictions.csv"
    )

# ==========================================
# 19. GPU PERFORMANCE PREDICTION API
# ==========================================

@app.route("/api/predict", methods=["POST"])
def predict():

    # Check that the trained model is available.

    if prediction_model is None:

        return jsonify({
            "error": "Prediction model is unavailable."
        }), 503

    # Validate the request content type.

    if not request.is_json:

        return jsonify({
            "error": "Request must contain JSON data."
        }), 400

    data = request.get_json(silent=True)

    if not isinstance(data, dict):

        return jsonify({
            "error": "Invalid JSON input."
        }), 400

    validated_features = {}

    warnings = []

    minimums = model_package.get(
        "feature_minimums", {}
    )

    maximums = model_package.get(
        "feature_maximums", {}
    )

    # ======================================
    # Validate hardware specification inputs
    # ======================================

    for feature in model_features:

        if feature not in data:

            return jsonify({
                "error": f"Missing required field: {feature}"
            }), 400

        if isinstance(data[feature], bool):

            return jsonify({
                "error": f"{feature} must be numeric."
            }), 400

        try:

            value = float(data[feature])

        except (ValueError, TypeError, OverflowError):

            return jsonify({
                "error": f"{feature} must be numeric."
            }), 400

        if not np.isfinite(value):

            return jsonify({
                "error": f"{feature} must be finite."
            }), 400

        if value <= 0:

            return jsonify({
                "error": f"{feature} must be greater than zero."
            }), 400

        if feature == "gpu_cores" and not value.is_integer():

            return jsonify({
                "error": "GPU core count must be a whole number."
            }), 400

        validated_features[feature] = value

        # Check whether the value is outside
        # the model's observed training range.

        minimum = minimums.get(feature)
        maximum = maximums.get(feature)

        if minimum is not None and value < minimum:

            warnings.append(
                f"{feature} is below the training range "
                f"({minimum:.2f})."
            )

        if maximum is not None and value > maximum:

            warnings.append(
                f"{feature} is above the training range "
                f"({maximum:.2f})."
            )

    # ======================================
    # Prepare input for the trained model
    # ======================================

    input_data = pd.DataFrame(
        [validated_features],
        columns=model_features
    )

    # ======================================
    # Generate prediction
    # ======================================

    try:

        prediction = float(
            prediction_model.predict(input_data)[0]
        )

        if not np.isfinite(prediction):

            return jsonify({
                "error": "Model returned an invalid prediction."
            }), 422

        if prediction <= 0:

            return jsonify({

                "error": (
                    "The model produced a non-positive "
                    "performance prediction."
                ),

                "warnings": warnings

            }), 422

        return jsonify({

            "success": True,

            "predicted_performance": round(
                prediction, 2
            ),

            "unit": "samples_per_minute",

            "model": model_package["model_name"],

            "manufacturer": model_package.get(
                "manufacturer", "NVIDIA"
            ),

            "scene": model_package.get(
                "scene", "monster"
            ),

            "backend": model_package.get(
                "backend", "OPTIX"
            ),

            "blender_version": model_package.get(
                "blender_version", "4.5.0"
            ),

            "validation_status": model_package.get(
                "validation_status", "Provisional"
            ),

            "input_features": validated_features,

            "outside_training_range": bool(warnings),

            "warnings": warnings,

            "disclaimer": (
                "This prediction estimates NVIDIA GPU "
                "performance under the Blender Monster "
                "workload using OptiX. Hardware specification "
                "matches remain provisional."
            )
        })

    except Exception as error:

        app.logger.error(str(error))

        return jsonify({
            "error": "Unable to generate GPU prediction."
        }), 500

# ==========================================
# 20. START LOCAL WEB SERVER
# ==========================================

if __name__ == "__main__":

    print("\n===== GPU ANALYTICS SERVER =====")

    print("Server: http://127.0.0.1:5000")

    print(f"Benchmark records: {len(df):,}")

    if prediction_model is not None:

        print(
            f"Prediction model: "
            f"{model_package['model_name']}"
        )

        print("Machine learning API: Available")

    else:

        print("Machine learning API: Unavailable")

    print("\nAvailable API endpoints:")

    print("/api/overview")
    print("/api/filters")
    print("/api/performance")
    print("/api/manufacturers")
    print("/api/workloads")
    print("/api/correlation")
    print("/api/architecture")
    print("/api/hardware-correlation")
    print("/api/model-results")
    print("/api/feature-importance")
    print("/api/predictions")
    print("/api/predict (POST)")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
