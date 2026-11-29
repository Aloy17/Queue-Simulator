
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import poisson, binom

from simulation import (
    run_monte_carlo,
    DAY_LENGTH,
    DEFAULT_ARRIVAL_RATE,
    DEFAULT_SERVICE_MEAN,
    DEFAULT_SERVICE_STD,
    DEFAULT_UNIFORM_MIN,
    DEFAULT_UNIFORM_MAX
)


# ==========================================
# CONFIGURATION
# ==========================================

NUM_DAYS = 10000
WAIT_LIMIT = 10

DATA_PATH = Path("data/synthetic_arrivals.csv")
RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"

RESULTS_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. POISSON DISTRIBUTION COMPARISON
# ==========================================

def analyze_poisson(data):

    observed = data["arrival_count"]

    arrival_rate = data["average_arrival_rate"].mean()

    max_arrivals = max(
        observed.max(),
        int(np.ceil(arrival_rate + 4 * np.sqrt(arrival_rate)))
    )

    values = np.arange(0, max_arrivals + 1)

    observed_probabilities = (
        observed.value_counts(normalize=True)
        .reindex(values, fill_value=0)
        .sort_index()
    )

    theoretical_probabilities = poisson.pmf(
        values,
        mu=arrival_rate
    )

    comparison = pd.DataFrame({
        "arrivals": values,
        "observed_frequency": (
            observed.value_counts()
            .reindex(values, fill_value=0)
            .values
        ),
        "observed_probability": observed_probabilities.values,
        "theoretical_probability": theoretical_probabilities
    })

    comparison.to_csv(
        RESULTS_DIR / "poisson_comparison.csv",
        index=False
    )

    # Plot
    x = np.arange(len(values))
    width = 0.4

    plt.figure(figsize=(11, 6))

    plt.bar(
        x - width / 2,
        comparison["observed_probability"],
        width,
        label="Observed"
    )

    plt.bar(
        x + width / 2,
        comparison["theoretical_probability"],
        width,
        label="Theoretical Poisson"
    )

    plt.xlabel("Number of customer arrivals")
    plt.ylabel("Probability")
    plt.title("Observed vs Theoretical Poisson Distribution")
    plt.xticks(x, values)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(PLOTS_DIR / "poisson_comparison.png", dpi=150)
    plt.close()

    return comparison


# ==========================================
# 2. BINOMIAL DISTRIBUTION EXPERIMENT
# ==========================================

def analyze_binomial():

    # Supplementary probability experiment:
    # 10 customers, each independently has a 20%
    # chance of requiring additional verification.

    n = 10
    p = 0.20

    values = np.arange(0, n + 1)

    probabilities = binom.pmf(
        values,
        n=n,
        p=p
    )

    results = pd.DataFrame({
        "number_of_customers": values,
        "probability": probabilities
    })

    results.to_csv(
        RESULTS_DIR / "binomial_distribution.csv",
        index=False
    )

    expected_value = binom.mean(n, p)
    variance = binom.var(n, p)

    print("\nBINOMIAL DISTRIBUTION")
    print("-" * 50)
    print(f"Number of trials: {n}")
    print(f"Probability of success: {p}")
    print(f"Expected value: {expected_value:.3f}")
    print(f"Variance: {variance:.3f}")

    plt.figure(figsize=(9, 5))

    plt.bar(values, probabilities)

    plt.xlabel("Number of customers requiring verification")
    plt.ylabel("Probability")
    plt.title("Binomial Distribution (n=10, p=0.20)")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(PLOTS_DIR / "binomial_distribution.png", dpi=150)
    plt.close()

    return results


# ==========================================
# 3. EXPECTATION AND VARIANCE
# ==========================================

def analyze_moments():

    arrival_rate = DEFAULT_ARRIVAL_RATE

    moments = pd.DataFrame([
        {
            "distribution": "Poisson",
            "expected_value": arrival_rate,
            "variance": arrival_rate
        },
        {
            "distribution": "Normal",
            "expected_value": DEFAULT_SERVICE_MEAN,
            "variance": DEFAULT_SERVICE_STD ** 2
        },
        {
            "distribution": "Uniform",
            "expected_value": (
                DEFAULT_UNIFORM_MIN + DEFAULT_UNIFORM_MAX
            ) / 2,
            "variance": (
                DEFAULT_UNIFORM_MAX - DEFAULT_UNIFORM_MIN
            ) ** 2 / 12
        },
        {
            "distribution": "Binomial",
            "expected_value": 10 * 0.20,
            "variance": 10 * 0.20 * 0.80
        }
    ])

    moments.to_csv(
        RESULTS_DIR / "distribution_moments.csv",
        index=False
    )

    print("\nDISTRIBUTION EXPECTATION AND VARIANCE")
    print("-" * 50)
    print(moments.round(3).to_string(index=False))

    return moments


# ==========================================
# 4. STAFFING COMPARISON
# ==========================================

def analyze_staffing(simulation_results):

    summary = (
        simulation_results
        .groupby("counters")
        .agg(
            average_wait_minutes=(
                "average_wait_minutes", "mean"
            ),
            probability_wait_exceeds_limit=(
                "probability_wait_exceeds_limit", "mean"
            ),
            average_idle_minutes_per_counter=(
                "average_idle_minutes_per_counter", "mean"
            ),
            average_utilization_pct=(
                "counter_utilization_pct", "mean"
            )
        )
        .reset_index()
    )

    summary["probability_wait_exceeds_limit"] *= 100

    summary["average_idle_pct"] = (
        summary["average_idle_minutes_per_counter"]
        / DAY_LENGTH
    ) * 100

    summary.to_csv(
        RESULTS_DIR / "staffing_comparison.csv",
        index=False
    )

    print("\nSTAFFING COMPARISON")
    print("=" * 85)
    print(summary.round(3).to_string(index=False))

    # Plot average waiting time
    plt.figure(figsize=(9, 5))

    plt.bar(
        summary["counters"].astype(str),
        summary["average_wait_minutes"]
    )

    plt.xlabel("Number of counters")
    plt.ylabel("Average waiting time (minutes)")
    plt.title("Average Waiting Time by Staffing Level")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(PLOTS_DIR / "waiting_time_comparison.png", dpi=150)
    plt.close()

    # Plot utilization and idle percentage
    plt.figure(figsize=(9, 5))

    x = np.arange(len(summary))
    width = 0.35

    plt.bar(
        x - width / 2,
        summary["average_utilization_pct"],
        width,
        label="Utilization"
    )

    plt.bar(
        x + width / 2,
        summary["average_idle_pct"],
        width,
        label="Idle time"
    )

    plt.xticks(x, summary["counters"])
    plt.xlabel("Number of counters")
    plt.ylabel("Percentage")
    plt.title("Counter Utilization vs Idle Time")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(PLOTS_DIR / "counter_utilization.png", dpi=150)
    plt.close()

    return summary


# ==========================================
# 5. CENTRAL LIMIT THEOREM EXPERIMENT
# ==========================================

def analyze_clt(simulation_results, counter_count=3, group_size=30):

    daily_results = (
        simulation_results[
            simulation_results["counters"] == counter_count
        ]
        .sort_values("day")
        .reset_index(drop=True)
    )

    daily_averages = daily_results["average_wait_minutes"]

    # Divide simulated days into groups of 30
    complete_groups = len(daily_averages) // group_size

    usable_values = daily_averages.iloc[
        :complete_groups * group_size
    ]

    sample_means = (
        usable_values
        .to_numpy()
        .reshape(complete_groups, group_size)
        .mean(axis=1)
    )

    clt_results = pd.DataFrame({
        "group_id": np.arange(1, complete_groups + 1),
        "sample_mean_wait": sample_means
    })

    clt_results.to_csv(
        RESULTS_DIR / "clt_sample_means.csv",
        index=False
    )

    # Plot individual daily averages and group means
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].hist(
        daily_averages,
        bins=40,
        density=True,
        edgecolor="black",
        alpha=0.75
    )

    axes[0].set_title("Daily Average Waiting Times")
    axes[0].set_xlabel("Average waiting time (minutes)")
    axes[0].set_ylabel("Density")

    axes[1].hist(
        sample_means,
        bins=25,
        density=True,
        edgecolor="black",
        alpha=0.75
    )

    axes[1].set_title(
        f"Average Wait Across Groups of {group_size} Days"
    )

    axes[1].set_xlabel("Mean waiting time (minutes)")
    axes[1].set_ylabel("Density")

    plt.tight_layout()

    plt.savefig(PLOTS_DIR / "central_limit_theorem.png", dpi=150)
    plt.close()

    print("\nCENTRAL LIMIT THEOREM EXPERIMENT")
    print("-" * 50)
    print(f"Individual simulated days: {len(daily_averages)}")
    print(f"Days per group: {group_size}")
    print(f"Number of sample means: {len(sample_means)}")
    print(f"Mean of sample means: {sample_means.mean():.3f}")
    print(f"Standard deviation of sample means: {sample_means.std():.3f}")

    return clt_results


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    print("\nLOADING SYNTHETIC DATASET")

    arrival_data = pd.read_csv(DATA_PATH)

    print(f"Loaded {len(arrival_data)} intervals.")

    # Run the Poisson comparison
    poisson_results = analyze_poisson(arrival_data)

    # Run Binomial experiment
    binomial_results = analyze_binomial()

    # Calculate distribution moments
    moments = analyze_moments()

    # Run 10,000-day Monte Carlo simulation
    print("\nRUNNING MONTE CARLO SIMULATION...")

    simulation_results = run_monte_carlo(
        num_days=NUM_DAYS,
        arrival_rate=DEFAULT_ARRIVAL_RATE,
        distribution="Normal",
        counters=(1, 2, 3),
        wait_limit=WAIT_LIMIT,
        seed=42
    )

    # Save complete simulation results
    simulation_results.to_csv(
        RESULTS_DIR / "simulation_results.csv",
        index=False
    )

    # Compare staffing levels
    staffing_results = analyze_staffing(simulation_results)

    # Demonstrate CLT
    clt_results = analyze_clt(
        simulation_results,
        counter_count=3,
        group_size=30
    )

    print("\n" + "=" * 60)
    print("STATISTICAL ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"Simulated days: {NUM_DAYS}")
    print(f"Results directory: {RESULTS_DIR}")
    print(f"Plots directory: {PLOTS_DIR}")
