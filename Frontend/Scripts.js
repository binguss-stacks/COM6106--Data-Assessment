
// ==========================================
// 1. DASHBOARD CONFIGURATION
// ==========================================

const chartConfig = {
    responsive: true,
    displaylogo: false,
    scrollZoom: false
};

const chartLayout = {
    paper_bgcolor: "#1e293b",
    plot_bgcolor: "#1e293b",
    font: {
        color: "#f1f5f9",
        family: "Arial"
    },
    margin: {
        l: 60,
        r: 30,
        t: 40,
        b: 60
    },
    xaxis: {
        gridcolor: "#334155"
    },
    yaxis: {
        gridcolor: "#334155"
    }
};

const colours = [
    "#38bdf8",
    "#22c55e",
    "#f59e0b",
    "#a78bfa",
    "#f43f5e",
    "#14b8a6"
];

const featureLabels = {
    gpu_cores: "GPU Cores",
    vram_gb: "VRAM",
    bandwidth_gbs: "Memory Bandwidth",
    boost_clock: "Boost Clock",
    tdp_watts: "TDP",
    fp32_performance: "FP32 Performance",
    samples_per_minute: "GPU Performance"
};


// ==========================================
// 2. HELPER FUNCTIONS
// ==========================================

function element(id) {
    return document.getElementById(id);
}

function formatNumber(value, decimals = 0) {
    return Number(value).toLocaleString("en-GB", {
        maximumFractionDigits: decimals
    });
}

async function fetchData(endpoint) {

    const response = await fetch(endpoint);

    if (!response.ok) {
        throw new Error(
            `${endpoint}: HTTP ${response.status}`
        );
    }

    return await response.json();
}

async function drawChart(id, traces, layout = {}) {

    if (typeof Plotly === "undefined") {
        throw new Error("Plotly failed to load.");
    }

    await Plotly.react(
        id,
        traces,
        {
            ...chartLayout,
            ...layout
        },
        chartConfig
    );
}

async function safeLoad(loader, targetId) {

    try {

        await loader();

        return true;

    } catch (error) {

        console.error(error);

        const target = element(targetId);

        if (target) {
            target.textContent =
                "Unable to load: " + error.message;
        }

        return false;
    }
}


// ==========================================
// 3. DATASET OVERVIEW
// ==========================================

async function loadOverview() {

    const data = await fetchData("/api/overview");

    element("total-benchmarks").textContent =
        formatNumber(data.total_benchmarks);

    element("unique-gpus").textContent =
        formatNumber(data.unique_gpus);

    element("median-performance").textContent =
        formatNumber(data.median_performance, 2);

    element("potential-outliers").textContent =
        formatNumber(data.potential_outliers);
}


// ==========================================
// 4. DASHBOARD FILTERS
// ==========================================

function populateSelect(id, values, includeAll) {

    const select = element(id);

    select.replaceChildren();

    if (includeAll) {
        select.add(new Option("All", "All"));
    }

    values.forEach(value => {
        select.add(new Option(value, value));
    });
}

async function loadFilters() {

    const data = await fetchData("/api/filters");

    populateSelect(
        "manufacturer",
        data.manufacturers,
        true
    );

    populateSelect(
        "scene",
        data.scenes,
        false
    );

    populateSelect(
        "backend",
        data.backends,
        true
    );

    element("scene").value = "monster";
    element("backend").value = "OPTIX";
}

function getFilters() {

    return new URLSearchParams({

        manufacturer: element("manufacturer").value,

        scene: element("scene").value,

        backend: element("backend").value,

        metric: element("metric").value,

        minimum: Math.max(
            1,
            parseInt(element("minimum").value, 10) || 30
        ),

        outliers: element("outliers").checked
    });
}

function resetFilters() {

    element("manufacturer").value = "All";
    element("scene").value = "monster";
    element("backend").value = "OPTIX";
    element("metric").value = "median";
    element("minimum").value = 30;
    element("outliers").checked = true;

    updateDashboard();
}


// ==========================================
// 5. GPU PERFORMANCE RANKING
// ==========================================

async function loadPerformance() {

    const filters = getFilters();

    const data = await fetchData(
        `/api/performance?${filters}`
    );

    const metric = filters.get("metric");

    if (data.length === 0) {

        await drawChart(
            "performance-chart",
            [],
            {
                height: 400,
                annotations: [{
                    text: "No GPUs match the selected filters.",
                    x: 0.5,
                    y: 0.5,
                    xref: "paper",
                    yref: "paper",
                    showarrow: false
                }]
            }
        );

        return;
    }

    const ranked = [...data].reverse();

    await drawChart(
        "performance-chart",
        [{
            type: "bar",
            orientation: "h",

            x: ranked.map(item => item[metric]),
            y: ranked.map(item => item.gpu_name),

            customdata: ranked.map(item => item.count),

            marker: {
                color: "#38bdf8"
            },

            hovertemplate:
                "%{y}<br>" +
                "Performance: %{x:.2f}<br>" +
                "Observations: %{customdata}" +
                "<extra></extra>"
        }],
        {
            height: Math.max(
                600,
                ranked.length * 28 + 100
            ),

            margin: {
                l: 220,
                r: 30,
                t: 40,
                b: 60
            },

            xaxis: {
                title: `${metric} samples per minute`,
                gridcolor: "#334155"
            },

            yaxis: {
                automargin: true
            }
        }
    );
}


// ==========================================
// 6. MANUFACTURER DISTRIBUTION
// ==========================================

async function loadManufacturers() {

    const data = await fetchData("/api/manufacturers");

    await drawChart(
        "manufacturer-chart",
        [{
            type: "pie",

            labels: data.map(item => item.manufacturer),
            values: data.map(item => item.count),

            hole: 0.55,

            marker: {
                colors: colours
            },

            textinfo: "percent",

            hovertemplate:
                "%{label}<br>" +
                "Benchmarks: %{value:,}<br>" +
                "Percentage: %{percent}" +
                "<extra></extra>"
        }],
        {
            height: 380,

            margin: {
                l: 20,
                r: 20,
                t: 20,
                b: 30
            },

            legend: {
                orientation: "h"
            }
        }
    );
}


// ==========================================
// 7. RENDERING WORKLOADS
// ==========================================

async function loadWorkloads() {

    const data = await fetchData("/api/workloads");

    await drawChart(
        "workload-chart",
        [
            {
                type: "bar",
                name: "Median",
                x: data.map(item => item.scene),
                y: data.map(item => item.median),
                marker: {
                    color: "#38bdf8"
                }
            },
            {
                type: "bar",
                name: "Mean",
                x: data.map(item => item.scene),
                y: data.map(item => item.mean),
                marker: {
                    color: "#a78bfa"
                }
            }
        ],
        {
            height: 380,
            barmode: "group",

            yaxis: {
                title: "Samples per minute",
                gridcolor: "#334155"
            }
        }
    );
}


// ==========================================
// 8. CORRELATION HEATMAP HELPER
// ==========================================

async function drawHeatmap(id, data, title) {

    const labels = data.labels.map(label =>
        featureLabels[label] || label.replaceAll("_", " ")
    );

    await drawChart(
        id,
        [{
            type: "heatmap",

            x: labels,
            y: labels,
            z: data.values,

            zmin: -1,
            zmax: 1,

            colorscale: [
                [0, "#991b1b"],
                [0.5, "#334155"],
                [1, "#1d4ed8"]
            ],

            text: data.values.map(row =>
                row.map(value =>
                    value === null
                        ? "N/A"
                        : Number(value).toFixed(2)
                )
            ),

            texttemplate: "%{text}",

            textfont: {
                color: "#ffffff"
            },

            hovertemplate:
                "%{x}<br>" +
                "%{y}<br>" +
                "Correlation: %{z:.3f}" +
                "<extra></extra>"
        }],
        {
            height: 520,

            title: {
                text: title,
                font: {
                    size: 15
                }
            },

            margin: {
                l: 150,
                r: 40,
                t: 50,
                b: 140
            },

            xaxis: {
                tickangle: -35,
                automargin: true
            },

            yaxis: {
                autorange: "reversed",
                automargin: true
            }
        }
    );
}


// ==========================================
// 9. BENCHMARK CORRELATION
// ==========================================

async function loadCorrelation() {

    const filters = getFilters();

    const data = await fetchData(
        `/api/correlation?${filters}`
    );

    await drawHeatmap(
        "correlation-chart",
        data,
        "Spearman Benchmark Correlation"
    );
}


// ==========================================
// 10. QUESTION 1 - GPU ARCHITECTURE
// ==========================================

async function loadArchitecture() {

    const data = await fetchData("/api/architecture");

    const ranked = [...data].sort(
        (a, b) =>
            a.median_performance - b.median_performance
    );

    await drawChart(
        "architecture-chart",
        [{
            type: "bar",
            orientation: "h",

            x: ranked.map(item => item.median_performance),

            y: ranked.map(item =>
                item.architecture || item["Unnamed: 0"]
            ),

            customdata: ranked.map(item => [
                item.gpu_models,
                item.benchmark_records
            ]),

            marker: {
                color: "#38bdf8"
            },

            hovertemplate:
                "%{y}<br>" +
                "Median performance: %{x:.2f}<br>" +
                "GPU models: %{customdata[0]}<br>" +
                "Benchmark records: %{customdata[1]}" +
                "<extra></extra>"
        }],
        {
            height: 400,

            margin: {
                l: 150,
                r: 30,
                t: 40,
                b: 60
            },

            xaxis: {
                title: "Median samples per minute",
                gridcolor: "#334155"
            },

            yaxis: {
                automargin: true
            }
        }
    );
}


// ==========================================
// 11. QUESTION 2 - HARDWARE CORRELATION
// ==========================================

async function loadHardwareCorrelation() {

    const method = element("correlation-method").value;

    const data = await fetchData(
        `/api/hardware-correlation?method=${method}`
    );

    const title = method === "pearson"
        ? "Pearson Hardware Correlation"
        : "Spearman Hardware Correlation";

    await drawHeatmap(
        "hardware-correlation-chart",
        data,
        title
    );
}


// ==========================================
// 12. QUESTION 3 - MODEL COMPARISON
// ==========================================

async function loadModelComparison() {

    const data = await fetchData("/api/model-results");

    await drawChart(
        "model-comparison-chart",
        [
            {
                type: "bar",
                name: "Test R²",
                x: data.map(item => item.model),
                y: data.map(item => item.test_r2),
                marker: {
                    color: "#38bdf8"
                }
            },
            {
                type: "bar",
                name: "Cross-validation R²",
                x: data.map(item => item.model),
                y: data.map(item => item.cv_r2),
                marker: {
                    color: "#a78bfa"
                }
            }
        ],
        {
            height: 420,

            title: {
                text: "Machine Learning Model Comparison",
                font: {
                    size: 15
                }
            },

            barmode: "group",

            xaxis: {
                automargin: true
            },

            yaxis: {
                title: "R² Score",
                gridcolor: "#334155",
                zeroline: true
            },

            legend: {
                orientation: "h"
            }
        }
    );
}


// ==========================================
// 13. ACTUAL VS PREDICTED PERFORMANCE
// ==========================================

async function loadPredictionComparison() {

    const data = await fetchData("/api/predictions");

    if (data.length === 0) {
        throw new Error("No prediction results available.");
    }

    const actual = data.map(
        item => item.actual_performance
    );

    const predicted = data.map(
        item => item.selected_model_prediction
    );

    const maximum = Math.max(
        ...actual,
        ...predicted
    ) * 1.05;

    const minimum = Math.min(
        0,
        ...actual,
        ...predicted
    );

    await drawChart(
        "prediction-comparison-chart",
        [
            {
                type: "scatter",
                mode: "markers",
                name: "Ridge Regression",

                x: actual,
                y: predicted,

                text: data.map(item => item.gpu_name),

                marker: {
                    color: "#38bdf8",
                    size: 10
                },

                hovertemplate:
                    "%{text}<br>" +
                    "Actual: %{x:.2f}<br>" +
                    "Predicted: %{y:.2f}" +
                    "<extra></extra>"
            },
            {
                type: "scatter",
                mode: "lines",
                name: "Perfect Prediction",

                x: [minimum, maximum],
                y: [minimum, maximum],

                line: {
                    color: "#22c55e",
                    dash: "dash"
                },

                hoverinfo: "skip"
            }
        ],
        {
            height: 450,

            title: {
                text: "Actual vs Predicted Performance",
                font: {
                    size: 15
                }
            },

            xaxis: {
                title: "Actual samples per minute",
                gridcolor: "#334155",
                range: [minimum, maximum]
            },

            yaxis: {
                title: "Predicted samples per minute",
                gridcolor: "#334155",
                range: [minimum, maximum]
            },

            legend: {
                orientation: "h"
            }
        }
    );
}


// ==========================================
// 14. GPU PERFORMANCE CALCULATOR
// ==========================================

async function predictPerformance(event) {

    event.preventDefault();

    const button = element("predict-button");
    const result = element("prediction-result");
    const status = element("prediction-status");
    const warnings = element("prediction-warnings");

    const features = [
        "gpu_cores",
        "vram_gb",
        "bandwidth_gbs",
        "boost_clock",
        "tdp_watts",
        "fp32_performance"
    ];

    const payload = {};

    result.textContent = "--";
    warnings.replaceChildren();

    for (const feature of features) {

        const value = Number(element(feature).value);

        if (!Number.isFinite(value) || value <= 0) {

            status.textContent =
                `Invalid value for ${feature}.`;

            return;
        }

        if (
            feature === "gpu_cores" &&
            !Number.isInteger(value)
        ) {
            status.textContent =
                "GPU cores must be a whole number.";

            return;
        }

        payload[feature] = value;
    }

    button.disabled = true;
    status.textContent = "Generating prediction...";

    try {

        const response = await fetch("/api/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(payload)
        });

        const data = await response.json();

        if (Array.isArray(data.warnings)) {

            data.warnings.forEach(message => {

                const paragraph =
                    document.createElement("p");

                paragraph.textContent = message;

                warnings.appendChild(paragraph);
            });
        }

        if (!response.ok) {
            throw new Error(
                data.error || "Prediction failed."
            );
        }

        result.textContent = formatNumber(
            data.predicted_performance,
            2
        );

        status.textContent =
            `${data.model} | ${data.scene} | ${data.backend}`;

        if (data.disclaimer) {

            const paragraph =
                document.createElement("p");

            paragraph.textContent = data.disclaimer;

            warnings.appendChild(paragraph);
        }

    } catch (error) {

        console.error(error);

        status.textContent =
            "Prediction error: " + error.message;

    } finally {

        button.disabled = false;
    }
}


// ==========================================
// 15. UPDATE DASHBOARD FILTERS
// ==========================================

async function updateDashboard() {

    const status = element("status");
    const applyButton = element("apply-filters");
    const resetButton = element("reset-filters");

    status.textContent = "Updating dashboard...";

    applyButton.disabled = true;
    resetButton.disabled = true;

    try {

        const results = await Promise.all([
            safeLoad(loadPerformance, "performance-chart"),
            safeLoad(loadCorrelation, "correlation-chart")
        ]);

        status.textContent = results.every(Boolean)
            ? "Dashboard filters applied."
            : "Some graphs failed to load. Check the graph messages.";

    } finally {

        applyButton.disabled = false;
        resetButton.disabled = false;
    }
}


// ==========================================
// 16. INITIALISE DASHBOARD
// ==========================================

async function initialiseDashboard() {

    console.log("GPU dashboard JavaScript started.");

    const status = element("status");

    status.textContent = "Loading dashboard...";

    element("apply-filters").addEventListener(
        "click",
        updateDashboard
    );

    element("reset-filters").addEventListener(
        "click",
        resetFilters
    );

    element("prediction-form").addEventListener(
        "submit",
        predictPerformance
    );

    element("correlation-method").addEventListener(
        "change",
        () => safeLoad(
            loadHardwareCorrelation,
            "hardware-correlation-chart"
        )
    );

    try {

        await loadOverview();
        await loadFilters();

    } catch (error) {

        console.error(error);

        status.textContent =
            "Dataset loading error: " + error.message;

        return;
    }

    if (typeof Plotly === "undefined") {

        status.textContent =
            "Plotly failed to load. Check your internet connection.";

        return;
    }

    const results = await Promise.all([

        safeLoad(
            loadPerformance,
            "performance-chart"
        ),

        safeLoad(
            loadManufacturers,
            "manufacturer-chart"
        ),

        safeLoad(
            loadWorkloads,
            "workload-chart"
        ),

        safeLoad(
            loadCorrelation,
            "correlation-chart"
        ),

        safeLoad(
            loadArchitecture,
            "architecture-chart"
        ),

        safeLoad(
            loadHardwareCorrelation,
            "hardware-correlation-chart"
        ),

        safeLoad(
            loadModelComparison,
            "model-comparison-chart"
        ),

        safeLoad(
            loadPredictionComparison,
            "prediction-comparison-chart"
        )
    ]);

    status.textContent = results.every(Boolean)
        ? "Dashboard loaded successfully."
        : "Some graphs failed to load. Check the graph messages.";
}

document.addEventListener(
    "DOMContentLoaded",
    initialiseDashboard
);
