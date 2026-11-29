import numpy as np
import pandas as pd


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

OPERATING_HOURS = 8
INTERVAL_DURATION = 15

DAY_LENGTH = OPERATING_HOURS * 60
TOTAL_INTERVALS = DAY_LENGTH // INTERVAL_DURATION

DEFAULT_ARRIVAL_RATE = 8

DEFAULT_SERVICE_MEAN = 5
DEFAULT_SERVICE_STD = 1.5

DEFAULT_UNIFORM_MIN = 3
DEFAULT_UNIFORM_MAX = 7

DEFAULT_WAIT_LIMIT = 10


# ==========================================
# ARRIVAL GENERATION
# ==========================================

def generate_arrivals(arrival_rate=DEFAULT_ARRIVAL_RATE, rng=None):
    """Generate customer arrivals using a Poisson process."""

    if arrival_rate < 0:
        raise ValueError("Arrival rate cannot be negative.")

    if rng is None:
        rng = np.random.default_rng()

    arrival_times = []

    for interval in range(TOTAL_INTERVALS):
        arrivals = rng.poisson(lam=arrival_rate)

        interval_start = interval * INTERVAL_DURATION
        interval_end = interval_start + INTERVAL_DURATION

        times = rng.uniform(
            interval_start,
            interval_end,
            size=arrivals
        )

        arrival_times.extend(times)

    return np.sort(np.array(arrival_times))


# ==========================================
# SERVICE TIME GENERATION
# ==========================================

def generate_service_times(
    customer_count,
    distribution="Normal",
    rng=None,
    normal_mean=DEFAULT_SERVICE_MEAN,
    normal_std=DEFAULT_SERVICE_STD,
    uniform_min=DEFAULT_UNIFORM_MIN,
    uniform_max=DEFAULT_UNIFORM_MAX
):
    """Generate positive service durations using Normal or Uniform distribution."""

    if customer_count < 0:
        raise ValueError("Customer count cannot be negative.")

    if rng is None:
        rng = np.random.default_rng()

    if distribution == "Normal":
        if normal_std <= 0:
            raise ValueError("Normal standard deviation must be positive.")

        if normal_mean <= 0:
            raise ValueError("Normal mean must be positive.")

        service_times = rng.normal(
            loc=normal_mean,
            scale=normal_std,
            size=customer_count
        )

        invalid = service_times <= 0

        while np.any(invalid):
            service_times[invalid] = rng.normal(
                loc=normal_mean,
                scale=normal_std,
                size=np.sum(invalid)
            )
            invalid = service_times <= 0

    elif distribution == "Uniform":
        if uniform_min <= 0 or uniform_max <= uniform_min:
            raise ValueError("Invalid Uniform distribution boundaries.")

        service_times = rng.uniform(
            low=uniform_min,
            high=uniform_max,
            size=customer_count
        )

    else:
        raise ValueError("Distribution must be 'Normal' or 'Uniform'.")

    return service_times


# ==========================================
# QUEUE SIMULATION
# ==========================================

def simulate_queue(
    arrival_times,
    service_times,
    num_counters,
    wait_limit=DEFAULT_WAIT_LIMIT
):
    """Simulate a first-come, first-served queue."""

    if num_counters < 1:
        raise ValueError("At least one counter is required.")

    if len(arrival_times) != len(service_times):
        raise ValueError("Arrival and service time arrays must have equal lengths.")

    if np.any(np.asarray(service_times) <= 0):
        raise ValueError("Service times must be positive.")

    if wait_limit < 0:
        raise ValueError("Wait limit cannot be negative.")

    counter_available_times = np.zeros(num_counters)
    counter_busy_times = np.zeros(num_counters)

    customer_waits = []

    for arrival, service in zip(arrival_times, service_times):

        counter_index = np.argmin(counter_available_times)

        service_start = max(
            arrival,
            counter_available_times[counter_index]
        )

        waiting_time = service_start - arrival
        service_end = service_start + service

        customer_waits.append(waiting_time)

        counter_available_times[counter_index] = service_end

        busy_start = max(service_start, 0)
        busy_end = min(service_end, DAY_LENGTH)

        counter_busy_times[counter_index] += max(
            0,
            busy_end - busy_start
        )

    customer_count = len(customer_waits)

    if customer_count > 0:
        average_wait = float(np.mean(customer_waits))

        customers_exceeding_limit = int(
            np.sum(np.array(customer_waits) > wait_limit)
        )

        probability_exceeding_limit = (
            customers_exceeding_limit / customer_count
        )
    else:
        average_wait = 0.0
        customers_exceeding_limit = 0
        probability_exceeding_limit = 0.0

    counter_idle_times = DAY_LENGTH - counter_busy_times

    total_idle_minutes = float(np.sum(counter_idle_times))

    average_idle_minutes_per_counter = float(
        np.mean(counter_idle_times)
    )

    counter_utilization_pct = float(
        np.mean(counter_busy_times / DAY_LENGTH) * 100
    )

    return {
        "customer_count": customer_count,
        "average_wait_minutes": average_wait,
        "probability_wait_exceeds_limit": probability_exceeding_limit,
        "customers_exceeding_wait_limit": customers_exceeding_limit,
        "total_idle_minutes": total_idle_minutes,
        "average_idle_minutes_per_counter": average_idle_minutes_per_counter,
        "counter_idle_minutes": counter_idle_times,
        "counter_utilization_pct": counter_utilization_pct
    }


# ==========================================
# MONTE CARLO SIMULATION
# ==========================================

def run_monte_carlo(
    num_days=10000,
    arrival_rate=DEFAULT_ARRIVAL_RATE,
    distribution="Normal",
    counters=(1, 2, 3),
    wait_limit=DEFAULT_WAIT_LIMIT,
    seed=42,
    normal_mean=DEFAULT_SERVICE_MEAN,
    normal_std=DEFAULT_SERVICE_STD,
    uniform_min=DEFAULT_UNIFORM_MIN,
    uniform_max=DEFAULT_UNIFORM_MAX
):
    """Run repeated daily simulations for different counter configurations."""

    if num_days < 1:
        raise ValueError("Number of simulation days must be positive.")

    if not counters or any(counter < 1 for counter in counters):
        raise ValueError("Counter configurations must be positive.")

    rng = np.random.default_rng(seed)

    results = []

    for day in range(1, num_days + 1):

        arrival_times = generate_arrivals(
            arrival_rate=arrival_rate,
            rng=rng
        )

        service_times = generate_service_times(
            customer_count=len(arrival_times),
            distribution=distribution,
            rng=rng,
            normal_mean=normal_mean,
            normal_std=normal_std,
            uniform_min=uniform_min,
            uniform_max=uniform_max
        )

        for num_counters in counters:

            daily_result = simulate_queue(
                arrival_times=arrival_times,
                service_times=service_times,
                num_counters=num_counters,
                wait_limit=wait_limit
            )

            daily_result["day"] = day
            daily_result["counters"] = num_counters

            results.append(daily_result)

    return pd.DataFrame(results)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    results = run_monte_carlo(
        num_days=1000,
        seed=42
    )

    summary = results.groupby("counters").agg(
        average_wait_minutes=("average_wait_minutes", "mean"),
        probability_wait_exceeds_limit=(
            "probability_wait_exceeds_limit", "mean"
        ),
        average_idle_minutes_per_counter=(
            "average_idle_minutes_per_counter", "mean"
        ),
        counter_utilization_pct=("counter_utilization_pct", "mean")
    )

    print("\nMONTE CARLO SIMULATION RESULTS")
    print(summary.round(3))
