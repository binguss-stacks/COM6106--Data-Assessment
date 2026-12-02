
// ==========================================
// 1. DASHBOARD CONFIGURATION
// ==========================================

const chartConfig = {
    responsive: true,
    displaylogo: false,
    scrollZoom: true,
    toImageButtonOptions: {
        format: "png",
        filename: "gpu_analysis",
        scale: 2
    }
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
        t: 30,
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

// ==========================================
// 2. API COMMUNICATION
// ==========================================

async function fetchData(endpoint) {

    const response = await fetch(endpoint);

    if (!response.ok) {
        throw new Error(
            `API request failed: ${response.status}`
        );
    }

    return await response.json();
}

function formatNumber(value, decimals = 0) {

    return Number(value).toLocaleString("en-GB", {
        maximumFractionDigits: decimals
    });
}

// ==========================================
// 3. LOAD DATASET OVERVIEW
// ==========================================

async function loadOverview() {

    const data = await fetchData("/api/overview");

    document.getElementById(
        "total-benchmarks"
    ).textContent = formatNumber(
        data.total_benchmarks
    );

    document.getElementById(
        "unique-gpus"
    ).textContent = formatNumber(
        data.unique_gpus
    );

    document.getElementById(
        "median-performance"
    ).textContent = formatNumber(
        data.median_performance, 2
    );

    document.getElementById(
        "potential-outliers"
    ).textContent = formatNumber(
        data.potential_outliers
    );
}

// ==========================================
// 4. LOAD FILTER OPTIONS
// ==========================================

function populateSelect(id, values, includeAll) {

    const select = document.getElementById(id);

    select.replaceChildren();

    if (includeAll) {

        const option = document.createElement("option");

        option.value = "All";
        option.textContent = "All";

        select.appendChild(option);
    }

    values.forEach(value => {

        const option = document.createElement("option");

        option.value = value;
        option.textContent = value;

        select.appendChild(option);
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

    document.getElementById("scene").value = "monster";

    document.getElementById("backend").value = "OPTIX";
}

// ==========================================
// 5. RETRIEVE SELECTED FILTERS
// ==========================================

function getFilters() {

    const minimum = Math.max(
        1,
        parseInt(
            document.getElementById("minimum").value
        ) || 30
    );

    return new URLSearchParams({

        manufacturer:
            document.getElementById("manufacturer").value,

        scene:
            document.getElementById("scene").value,

        backend:
            document.getElementById("backend").value,

        metric:
            document.getElementById("metric").value,

        minimum: minimum,

        outliers:
            document.getElementById("outliers").checked
    });
}

// ==========================================
// 6. GPU PERFORMANCE GRAPH
// ==========================================

async function loadPerformance(filters) {

    const data = await fetchData(
        `/api/performance?${filters.toString()}`
    );

    const metric = filters.get("metric");

    if (data.length === 0) {

        Plotly.react(
            "performance-chart",
            [],
            {
                ...chartLayout,
                annotations: [{
                    text: "No GPUs match the selected filters.",
                    showarrow: false,
                    x: 0.5,
                    y: 0.5,
                    xref: "paper",
                    yref: "paper"
                }]
            },
            chartConfig
        );

        return;
    }

    const ranked = [...data].reverse();

    const trace = {

        type: "bar",
        orientation: "h",

        x: ranked.map(gpu => gpu[metric]),
        y: ranked.map(gpu => gpu.gpu_name),

        customdata: ranked.map(gpu => [
            gpu.count,
            gpu.mean,
            gpu.median,
            gpu.std
        ]),

        marker: {
            color: "#38bdf8"
        },

        hovertemplate:
            "<b>%{y}</b><br>" +
            "Performance: %{x:.2f}<br>" +
            "Observations: %{customdata[0]}<br>" +
            "Mean: %{customdata[1]:.2f}<br>" +
            "Median: %{customdata[2]:.2f}<br>" +
            "Standard deviation: %{customdata[3]:.2f}" +
            "<extra></extra>"
    };

    const layout = {

        ...chartLayout,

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
        },

        title: {
            text: `${filters.get("scene")} | ${filters.get("backend")}`,
            font: { size: 15 }
        }
    };

    Plotly.react(
        "performance-chart",
        [trace],
        layout,
        chartConfig
    );
}

// ==========================================
// 7. MANUFACTURER DISTRIBUTION
// ==========================================

async function loadManufacturers() {

    const data = await fetchData("/api/manufacturers");

    const trace = {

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
    };

    Plotly.react(
        "manufacturer-chart",
        [trace],
        {
            ...chartLayout,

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
        },
        chartConfig
    );
}

// ==========================================
// 8. RENDERING WORKLOAD COMPARISON
// ==========================================

async function loadWorkloads() {

    const data = await fetchData("/api/workloads");

    const medianTrace = {

        type: "bar",

        name: "Median",

        x: data.map(item => item.scene),

        y: data.map(item => item.median),

        marker: {
            color: "#38bdf8"
        }
    };

    const meanTrace = {

        type: "bar",

        name: "Mean",

        x: data.map(item => item.scene),

        y: data.map(item => item.mean),

        marker: {
            color: "#a78bfa"
        }
    };

    Plotly.react(
        "workload-chart",
        [medianTrace, meanTrace],
        {
            ...chartLayout,

            height: 380,

            barmode: "group",

            yaxis: {
                title: "Samples per minute",
                gridcolor: "#334155"
            }
        },
        chartConfig
    );
}

// ==========================================
// 9. SPEARMAN CORRELATION HEATMAP
// ==========================================

async function loadCorrelation(filters) {

    const data = await fetchData(
        `/api/correlation?${filters.toString()}`
    );

    const labels = data.labels.map(
        label => label.replaceAll("_", " ")
    );

    const trace = {

        type: "heatmap",

        x: labels,
        y: labels,
        z: data.values,

        zmin: -1,
        zmax: 1,

        colorscale: [
            [0, "#dc2626"],
            [0.5, "#f8fafc"],
            [1, "#2563eb"]
        ],

        text: data.values.map(row =>
            row.map(value =>
                value === null ? "N/A" : value.toFixed(2)
            )
        ),

        texttemplate: "%{text}",

        hovertemplate:
            "%{x}<br>" +
            "%{y}<br>" +
            "Correlation: %{z:.3f}" +
            "<extra></extra>"
    };

    Plotly.react(
        "correlation-chart",
        [trace],
        {
            ...chartLayout,

            height: 480,

            margin: {
                l: 150,
                r: 40,
                t: 30,
                b: 150
            },

            xaxis: {
                tickangle: -35,
                automargin: true
            },

            yaxis: {
                autorange: "reversed",
                automargin: true
            }
        },
        chartConfig
    );
}

// ==========================================
// 10. APPLY DASHBOARD FILTERS
// ==========================================

async function updateDashboard() {

    const status = document.getElementById("status");

    const applyButton = document.getElementById(
        "apply-filters"
    );

    const resetButton = document.getElementById(
        "reset-filters"
    );

    status.textContent = "Updating graphs...";

    applyButton.disabled = true;
    resetButton.disabled = true;

    try {

        const filters = getFilters();

        await Promise.all([
            loadPerformance(filters),
            loadCorrelation(filters)
        ]);

        status.textContent =
            "GPU ranking and correlation filters applied.";

    } catch (error) {

        console.error(error);

        status.textContent =
            "Unable to load graphs: " + error.message;

    } finally {

        applyButton.disabled = false;
        resetButton.disabled = false;
    }
}

// ==========================================
// 11. RESET FILTERS
// ==========================================

function resetFilters() {

    document.getElementById(
        "manufacturer"
    ).value = "All";

    document.getElementById(
        "scene"
    ).value = "monster";

    document.getElementById(
        "backend"
    ).value = "OPTIX";

    document.getElementById(
        "metric"
    ).value = "median";

    document.getElementById(
        "minimum"
    ).value = 30;

    document.getElementById(
        "outliers"
    ).checked = true;

    updateDashboard();
}

// ==========================================
// 12. INITIALISE DASHBOARD
// ==========================================

document.addEventListener(
    "DOMContentLoaded",
    async () => {

        const status = document.getElementById("status");

        try {

            if (typeof Plotly === "undefined") {
                throw new Error("Plotly failed to load.");
            }

            status.textContent = "Loading dashboard...";

            await Promise.all([
                loadOverview(),
                loadFilters(),
                loadManufacturers(),
                loadWorkloads()
            ]);

            await updateDashboard();

            document.getElementById(
                "apply-filters"
            ).addEventListener(
                "click",
                updateDashboard
            );

            document.getElementById(
                "reset-filters"
            ).addEventListener(
                "click",
                resetFilters
            );

        } catch (error) {

            console.error(error);

            status.textContent =
                "Dashboard error: " + error.message;
        }
    }
);
