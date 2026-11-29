import numpy as np
import pandas as pd
import streamlit as st

from simulation import (
    run_monte_carlo,
    DEFAULT_ARRIVAL_RATE,
    DEFAULT_SERVICE_MEAN,
    DEFAULT_SERVICE_STD,
    DEFAULT_UNIFORM_MIN,
    DEFAULT_UNIFORM_MAX,
    DEFAULT_WAIT_LIMIT,
)

st.set_page_config(
    page_title="Queue Simulation Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("Queue Simulation and Staffing Analysis")
st.write(
    "Explore how customer arrivals, service times and counter availability "
    "affect waiting times and operational efficiency."
)

# --------------------------------------------------
# Sidebar: simulation configuration
# --------------------------------------------------

st.sidebar.header("Simulation Settings")

arrival_rate = st.sidebar.slider(
    "Average arrivals per 15 minutes",
    min_value=1,
    max_value=20,
    value=DEFAULT_ARRIVAL_RATE,
)

service_distribution = st.sidebar.selectbox(
    "Service-time distribution",
    ["Normal", "Uniform"],
)

if service_distribution == "Normal":
    service_mean = st.sidebar.slider(
        "Mean service time (minutes)",
        min_value=1.0,
        max_value=15.0,
        value=float(DEFAULT_SERVICE_MEAN),
        step=0.5,
    )

    service_std = st.sidebar.slider(
        "Service-time standard deviation",
        min_value=0.1,
        max_value=5.0,
        value=float(DEFAULT_SERVICE_STD),
        step=0.1,
    )

    uniform_min = DEFAULT_UNIFORM_MIN
    uniform_max = DEFAULT_UNIFORM_MAX

else:
    uniform_min = st.sidebar.slider(
        "Minimum service time (minutes)",
        min_value=1.0,
        max_value=10.0,
        value=float(DEFAULT_UNIFORM_MIN),
        step=0.5,
    )

    uniform_max = st.sidebar.slider(
        "Maximum service time (minutes)",
        min_value=uniform_min + 0.5,
        max_value=20.0,
        value=max(float(DEFAULT_UNIFORM_MAX), uniform_min + 0.5),
        step=0.5,
    )

    service_mean = DEFAULT_SERVICE_MEAN
    service_std = DEFAULT_SERVICE_STD

wait_limit = st.sidebar.slider(
    "Waiting-time limit (minutes)",
    min_value=1,
    max_value=60,
    value=DEFAULT_WAIT_LIMIT,
)

simulation_days = st.sidebar.select_slider(
    "Number of simulated days",
    options=[100, 500, 1000, 2000, 5000, 10000],
    value=2000,
)

random_seed = st.sidebar.number_input(
    "Random seed",
    min_value=0,
    max_value=100000,
    value=42,
    step=1,
)

# --------------------------------------------------
# Run simulation
# --------------------------------------------------

@st.cache_data(show_spinner=False)
def run_cached_simulation(
    days,
    rate,
    distribution,
    counters,
    waiting_limit,
    seed,
    mean,
    std,
    minimum,
    maximum,
):
    return run_monte_carlo(
        num_days=days,
        arrival_rate=rate,
        distribution=distribution,
        counters=counters,
        wait_limit=waiting_limit,
        seed=seed,
        normal_mean=mean,
        normal_std=std,
        uniform_min=minimum,
        uniform_max=maximum,
    )


with st.spinner("Running Monte Carlo simulation..."):
    results = run_cached_simulation(
        simulation_days,
        arrival_rate,
        service_distribution,
        (1, 2, 3),
        wait_limit,
        int(random_seed),
        service_mean,
        service_std,
        uniform_min,
        uniform_max,
    )

# --------------------------------------------------
# Results summary
# --------------------------------------------------

results = results.copy()

# Calculate total waiting time for every simulated day.
results["total_wait_minutes"] = (
    results["average_wait_minutes"] * results["customer_count"]
)

# Aggregate customer-level statistics across all simulated days.
summary = (
    results.groupby("counters")
    .agg(
        total_wait_minutes=("total_wait_minutes", "sum"),
        total_customers=("customer_count", "sum"),
        total_customers_exceeding_limit=(
            "customers_exceeding_wait_limit",
            "sum",
        ),
        average_idle_minutes_per_counter=(
            "average_idle_minutes_per_counter",
            "mean",
        ),
        counter_utilization_pct=("counter_utilization_pct", "mean"),
    )
    .reset_index()
)

# Customer-weighted average waiting time.
summary["average_wait_minutes"] = np.divide(
    summary["total_wait_minutes"],
    summary["total_customers"],
    out=np.zeros(len(summary), dtype=float),
    where=summary["total_customers"].to_numpy() != 0,
)

# Customer-weighted probability of exceeding the waiting-time limit.
summary["probability_wait_exceeds_limit"] = (
    np.divide(
        summary["total_customers_exceeding_limit"],
        summary["total_customers"],
        out=np.zeros(len(summary), dtype=float),
        where=summary["total_customers"].to_numpy() != 0,
    )
    * 100
)

# Remove intermediate calculation columns from the displayed summary.
summary = summary[
    [
        "counters",
        "average_wait_minutes",
        "probability_wait_exceeds_limit",
        "average_idle_minutes_per_counter",
        "counter_utilization_pct",
    ]
]

# --------------------------------------------------
# Results display
# --------------------------------------------------

st.subheader("Staffing Comparison")

col1, col2, col3 = st.columns(3)

best_row = summary.loc[summary["average_wait_minutes"].idxmin()]

with col1:
    st.metric(
        "Lowest average waiting time",
        f"{best_row['average_wait_minutes']:.2f} min",
        f"{int(best_row['counters'])} counters",
    )

with col2:
    st.metric(
        "Selected simulation days",
        f"{simulation_days:,}",
    )

with col3:
    st.metric(
        "Arrival rate",
        f"{arrival_rate} customers / 15 min",
    )

st.dataframe(
    summary.style.format({
        "average_wait_minutes": "{:.2f}",
        "probability_wait_exceeds_limit": "{:.2f}%",
        "average_idle_minutes_per_counter": "{:.2f}",
        "counter_utilization_pct": "{:.2f}%",
    }),
    use_container_width=True,
    hide_index=True,
)

# --------------------------------------------------
# Visual comparisons
# --------------------------------------------------

st.subheader("Average Waiting Time")

wait_chart = summary.set_index("counters")[
    ["average_wait_minutes"]
]
st.bar_chart(wait_chart)

st.subheader("Counter Utilization")

utilization_chart = summary.set_index("counters")[
    ["counter_utilization_pct"]
]
st.bar_chart(utilization_chart)

st.subheader("Average Idle Time per Counter")

idle_chart = summary.set_index("counters")[
    ["average_idle_minutes_per_counter"]
]
st.bar_chart(idle_chart)

# --------------------------------------------------
# Waiting-time distribution
# --------------------------------------------------

st.subheader("Distribution of Daily Average Waiting Times")

selected_counters = st.selectbox(
    "Choose counter configuration",
    [1, 2, 3],
    index=2,
)

selected_data = results[
    results["counters"] == selected_counters
]["average_wait_minutes"]

hist_counts, bin_edges = np.histogram(selected_data, bins=30)

histogram = pd.DataFrame({
    "Waiting-time range (minutes)": [
        f"{bin_edges[i]:.1f}–{bin_edges[i + 1]:.1f}"
        for i in range(len(hist_counts))
    ],
    "Number of simulated days": hist_counts,
})

st.bar_chart(
    histogram.set_index("Waiting-time range (minutes)")
)

# --------------------------------------------------
# Download results
# --------------------------------------------------

st.subheader("Export Results")

download_col1, download_col2 = st.columns(2)

with download_col1:
    st.download_button(
        "Download staffing comparison CSV",
        data=summary.to_csv(index=False).encode("utf-8"),
        file_name="staffing_comparison.csv",
        mime="text/csv",
    )

with download_col2:
    st.download_button(
        "Download full simulation CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="simulation_results.csv",
        mime="text/csv",
    )

# --------------------------------------------------
# Dataset information
# --------------------------------------------------

st.subheader("Synthetic Arrival Dataset")

try:
    arrival_data = pd.read_csv("data/synthetic_arrivals.csv")
    st.dataframe(arrival_data, use_container_width=True)

    st.caption(
        "This is a synthetic dataset generated using a Poisson "
        "distribution. It is not real customer transaction data."
    )
except FileNotFoundError:
    st.warning("The synthetic arrival dataset was not found.")

st.divider()

st.caption(
    "Queue Simulation Project | Monte Carlo simulation | "
    "NumPy, Pandas and Streamlit"
)
