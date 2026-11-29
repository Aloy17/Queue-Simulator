
import numpy as np
import pandas as pd
from pathlib import Path


# ---------------------------------
# SIMULATION CONFIGURATION
# ---------------------------------

ARRIVAL_RATE = 8
INTERVAL_DURATION = 15
TOTAL_INTERVALS = 32

RANDOM_SEED = 42


# ---------------------------------
# GENERATE SYNTHETIC ARRIVAL DATA
# ---------------------------------

def generate_arrival_data():

    # Create a random number generator
    rng = np.random.default_rng(RANDOM_SEED)

    # Generate customer arrivals using Poisson distribution
    arrivals = rng.poisson(
        lam=ARRIVAL_RATE,
        size=TOTAL_INTERVALS
    )

    # Generate interval start times
    start_times = pd.date_range(
        start="2026-11-30 09:00",
        periods=TOTAL_INTERVALS,
        freq=f"{INTERVAL_DURATION}min"
    )

    # Create a DataFrame
    data = pd.DataFrame({
        "interval_id": range(1, TOTAL_INTERVALS + 1),
        "start_time": start_times,
        "duration_minutes": INTERVAL_DURATION,
        "arrival_count": arrivals,
        "average_arrival_rate": ARRIVAL_RATE
    })

    # Create data directory
    output_directory = Path("data")
    output_directory.mkdir(exist_ok=True)

    # Save CSV file
    output_path = output_directory / "synthetic_arrivals.csv"

    data.to_csv(output_path, index=False)

    print("\nSYNTHETIC DATASET GENERATED")
    print("-" * 40)

    print(data.to_string(index=False))

    print("\nDATASET SUMMARY")
    print("-" * 40)

    print(f"Total intervals: {TOTAL_INTERVALS}")
    print(f"Total arrivals: {data['arrival_count'].sum()}")
    print(f"Observed average arrivals: {data['arrival_count'].mean():.2f}")
    print(f"Theoretical average arrivals: {ARRIVAL_RATE}")

    print(f"\nDataset saved to: {output_path}")


if __name__ == "__main__":
    generate_arrival_data()
