
import numpy as np
import pytest

from simulation import (
    DAY_LENGTH,
    TOTAL_INTERVALS,
    generate_arrivals,
    generate_service_times,
    simulate_queue,
    run_monte_carlo,
)


# ==========================================
# ARRIVAL GENERATION TESTS
# ==========================================

def test_arrivals_are_sorted():
    rng = np.random.default_rng(42)

    arrivals = generate_arrivals(8, rng)

    assert np.all(np.diff(arrivals) >= 0)


def test_arrivals_are_within_operating_day():
    rng = np.random.default_rng(42)

    arrivals = generate_arrivals(8, rng)

    assert np.all(arrivals >= 0)
    assert np.all(arrivals < DAY_LENGTH)


def test_zero_arrival_rate_generates_no_customers():
    rng = np.random.default_rng(42)

    arrivals = generate_arrivals(0, rng)

    assert len(arrivals) == 0


def test_arrival_count_is_reasonable():
    rng = np.random.default_rng(42)

    arrivals = generate_arrivals(8, rng)

    assert len(arrivals) > 100
    assert len(arrivals) < 400


# ==========================================
# SERVICE TIME GENERATION TESTS
# ==========================================

def test_normal_service_times_are_positive():
    rng = np.random.default_rng(42)

    services = generate_service_times(
        1000, "Normal", rng
    )

    assert len(services) == 1000
    assert np.all(services > 0)


def test_uniform_service_times_are_within_bounds():
    rng = np.random.default_rng(42)

    services = generate_service_times(
        1000,
        "Uniform",
        rng,
        uniform_min=3,
        uniform_max=7
    )

    assert len(services) == 1000
    assert np.all(services >= 3)
    assert np.all(services <= 7)


def test_invalid_distribution_raises_error():
    rng = np.random.default_rng(42)

    with pytest.raises(ValueError):
        generate_service_times(
            100, "Exponential", rng
        )


def test_invalid_normal_parameters_raise_error():
    rng = np.random.default_rng(42)

    with pytest.raises(ValueError):
        generate_service_times(
            100,
            "Normal",
            rng,
            normal_mean=0
        )


def test_invalid_uniform_bounds_raise_error():
    rng = np.random.default_rng(42)

    with pytest.raises(ValueError):
        generate_service_times(
            100,
            "Uniform",
            rng,
            uniform_min=7,
            uniform_max=3
        )


# ==========================================
# QUEUE SIMULATION TESTS
# ==========================================

def test_single_customer_has_zero_waiting_time():
    arrivals = np.array([10.0])
    services = np.array([5.0])

    result = simulate_queue(
        arrivals,
        services,
        num_counters=1
    )

    assert result["customer_count"] == 1
    assert result["average_wait_minutes"] == 0


def test_fcfs_waiting_time_is_calculated_correctly():
    arrivals = np.array([0.0, 1.0, 2.0])
    services = np.array([5.0, 5.0, 5.0])

    result = simulate_queue(
        arrivals,
        services,
        num_counters=1
    )

    # Waiting times: 0, 4, 8
    assert result["average_wait_minutes"] == pytest.approx(4.0)


def test_multiple_counters_reduce_waiting_time():
    arrivals = np.array([0.0, 1.0, 2.0])
    services = np.array([5.0, 5.0, 5.0])

    one_counter = simulate_queue(
        arrivals, services, 1
    )

    two_counters = simulate_queue(
        arrivals, services, 2
    )

    assert (
        two_counters["average_wait_minutes"]
        < one_counter["average_wait_minutes"]
    )


def test_wait_limit_probability():
    arrivals = np.array([0.0, 1.0, 2.0])
    services = np.array([5.0, 5.0, 5.0])

    result = simulate_queue(
        arrivals,
        services,
        num_counters=1,
        wait_limit=5
    )

    # Waiting times: 0, 4, 8
    # Only one customer waits more than 5 minutes.
    assert result["probability_wait_exceeds_limit"] == pytest.approx(1 / 3)


def test_empty_queue_returns_zero_wait():
    arrivals = np.array([])
    services = np.array([])

    result = simulate_queue(
        arrivals,
        services,
        num_counters=2
    )

    assert result["customer_count"] == 0
    assert result["average_wait_minutes"] == 0
    assert result["probability_wait_exceeds_limit"] == 0


def test_idle_time_and_utilization():
    arrivals = np.array([0.0])
    services = np.array([10.0])

    result = simulate_queue(
        arrivals,
        services,
        num_counters=1
    )

    assert result["total_idle_minutes"] == pytest.approx(
        DAY_LENGTH - 10
    )

    assert result["counter_utilization_pct"] == pytest.approx(
        (10 / DAY_LENGTH) * 100
    )


def test_mismatched_arrays_raise_error():
    arrivals = np.array([0.0, 1.0])
    services = np.array([5.0])

    with pytest.raises(ValueError):
        simulate_queue(arrivals, services, 1)


def test_zero_counters_raise_error():
    with pytest.raises(ValueError):
        simulate_queue(
            np.array([0.0]),
            np.array([5.0]),
            0
        )


def test_nonpositive_service_time_raises_error():
    with pytest.raises(ValueError):
        simulate_queue(
            np.array([0.0]),
            np.array([0.0]),
            1
        )


# ==========================================
# MONTE CARLO TESTS
# ==========================================

def test_monte_carlo_returns_all_staffing_configurations():
    results = run_monte_carlo(
        num_days=10,
        counters=(1, 2, 3),
        seed=42
    )

    assert results["day"].nunique() == 10
    assert set(results["counters"].unique()) == {1, 2, 3}
    assert len(results) == 30


def test_monte_carlo_is_reproducible():
    first = run_monte_carlo(
        num_days=5,
        seed=42
    )

    second = run_monte_carlo(
        num_days=5,
        seed=42
    )

    assert first.equals(second)


def test_monte_carlo_supports_uniform_distribution():
    results = run_monte_carlo(
        num_days=5,
        distribution="Uniform",
        seed=42
    )

    assert len(results) == 15
    assert results["average_wait_minutes"].notna().all()


def test_invalid_number_of_days_raises_error():
    with pytest.raises(ValueError):
        run_monte_carlo(num_days=0)


def test_invalid_arrival_rate_raises_error():
    with pytest.raises(ValueError):
        run_monte_carlo(
            num_days=1,
            arrival_rate=-1
        )
