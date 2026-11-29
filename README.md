# Queue Simulation Using Probability and Monte Carlo Methods

A Python-based queue simulation project that studies customer arrivals, service times, waiting times, and counter utilization using probability distributions and Monte Carlo simulation.

The project models an eight-hour service operation and compares the performance of one, two, and three service counters. A Streamlit dashboard allows users to experiment with simulation parameters and observe how staffing levels affect queue performance.

## 1. Project Objectives

- Model customer arrivals using the Poisson distribution.
- Model service durations using Normal and Uniform distributions.
- Simulate a first-come, first-served (FCFS) queue.
- Compare one, two, and three service counters.
- Calculate average customer waiting time and the probability of exceeding a waiting-time limit.
- Measure counter idle time and utilization.
- Compare observed arrival frequencies with theoretical Poisson probabilities.
- Demonstrate the Central Limit Theorem (CLT) using repeated simulations.
- Apply Monte Carlo methods to evaluate queue performance over many simulated days.

## 2. Mathematical Concepts

| Concept | Application |
|---|---|
| Discrete random variables | Number of customer arrivals |
| Poisson distribution | Customer arrivals in fixed time intervals |
| Normal distribution | Service durations |
| Uniform distribution | Alternative service-duration model |
| Binomial distribution | Supplementary probability experiment |
| Expected value | Theoretical average of a random variable |
| Variance | Measure of dispersion |
| Monte Carlo simulation | Repeated simulation of operating days |
| Central Limit Theorem | Distribution of averages across simulated days |

### Poisson Distribution

Customer arrivals in each 15-minute interval are modelled using a Poisson random variable:

\[
N \sim \operatorname{Poisson}(\lambda)
\]

The probability of observing \(k\) arrivals is:

\[
P(N=k)=\frac{e^{-\lambda}\lambda^k}{k!}
\]

For the default configuration, the arrival rate is:

\[
\lambda=8
\]

Therefore, the expected number of arrivals and the variance are both 8 per interval.

### Service-Time Distributions

**Normal distribution**

\[
S\sim N(\mu,\sigma^2)
\]

Default parameters:

\[
\mu=5,\qquad \sigma=1.5
\]

Non-positive service durations are rejected and resampled.

**Uniform distribution**

\[
S\sim U(a,b)
\]

Default parameters:

\[
a=3,\qquad b=7
\]

Its expected value and variance are:

\[
E[S]=\frac{a+b}{2}
\]

\[
\operatorname{Var}(S)=\frac{(b-a)^2}{12}
\]

### Queue Waiting Time

Customers are served in first-come, first-served order.

For a customer arriving at time \(A_j\), whose assigned counter becomes available at time \(C_j\), the service start time is:

\[
B_j=\max(A_j,C_j)
\]

The waiting time is:

\[
W_j=B_j-A_j
\]

The simulation assigns each customer to the earliest available counter.

### Monte Carlo Simulation

The simulation is repeated over many operating days.

For \(n\) customers, the average waiting time is:

\[
\overline{W}=\frac{1}{n}\sum_{j=1}^{n}W_j
\]

For a selected waiting-time limit \(L\), the estimated probability of exceeding the limit is:

\[
P(W>L)\approx
\frac{\text{Number of customers with }W_j>L}
{\text{Total number of customers}}
\]

### Central Limit Theorem

The Central Limit Theorem states that, under suitable conditions, the distribution of sample means approaches a Normal distribution as the sample size increases.

The project groups simulated daily average waiting times into groups of 30 days and calculates the mean of each group.

## 3. Default Simulation Configuration

| Parameter | Default value |
|---|---:|
| Operating hours | 8 hours |
| Operating day | 480 minutes |
| Interval duration | 15 minutes |
| Number of intervals | 32 |
| Arrival rate | 8 customers per interval |
| Normal service mean | 5 minutes |
| Normal service standard deviation | 1.5 minutes |
| Uniform service range | 3–7 minutes |
| Waiting-time limit | 10 minutes |
| Monte Carlo simulation days | 10,000 |
| Random seed | 42 |
| Counter configurations | 1, 2, 3 |

These are configurable simulation assumptions, not measurements from a real service facility.

## 4. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- SciPy
- Streamlit
- Pytest

## 5. Project Structure

```text
Queue-Simulator/
├── app.py
├── simulation.py
├── analysis.py
├── data_generator.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── synthetic_arrivals.csv
├── results/
│   ├── binomial_distribution.csv
│   ├── clt_sample_means.csv
│   ├── distribution_moments.csv
│   ├── poisson_comparison.csv
│   ├── simulation_results.csv
│   ├── staffing_comparison.csv
│   └── plots/
└── tests/
    └── test_simulation.py
```

## 6. Installation and Setup

### Prerequisites

- Python 3.13 or later
- Git

### Step 1: Clone the repository

```bash
git clone https://github.com/Aloy17/Queue-Simulator.git
```

### Step 2: Navigate into the project directory

```bash
cd Queue-Simulator
```

### Step 3: Create a virtual environment

**macOS/Linux:**

```bash
python3 -m venv .venv
```

**Windows:**

```bash
python -m venv .venv
```

### Step 4: Activate the virtual environment

**macOS/Linux:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

After activation, `(.venv)` should appear in your terminal prompt.

### Step 5: Install the dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This installs the libraries required to run the application, perform statistical analysis, and execute tests.

## 7. How to Run the Project

All commands in this section should be executed from the root `Queue-Simulator` directory with the virtual environment activated.

### A. Run the interactive Streamlit application

Execute:

```bash
streamlit run app.py
```

Streamlit starts a local web server. The terminal displays a local URL, usually:

```text
http://localhost:8501
```

Open this address in your browser to access the Queue Simulation dashboard.

**Using the dashboard:**

1. Adjust the customer arrival rate.
2. Select the service-time distribution: Normal or Uniform.
3. Configure the service-time parameters.
4. Set the maximum acceptable waiting-time limit.
5. Select the number of simulation days.
6. Run the simulation using the dashboard controls.
7. Compare the performance of one, two, and three counters.
8. Examine the waiting-time, counter-utilization, and other visualizations.
9. Download the simulation results if required.

To stop the application, return to the terminal where Streamlit is running and press `Ctrl + C`.

### B. Run the statistical analysis

The analysis script performs the Monte Carlo experiment and generates the statistical results and visualizations.

Execute:

```bash
python analysis.py
```

This script:

1. Loads the synthetic arrival dataset.
2. Compares observed arrival frequencies with theoretical Poisson probabilities.
3. Demonstrates the Binomial distribution.
4. Calculates the expectation and variance of selected distributions.
5. Runs the Monte Carlo queue simulation.
6. Compares staffing configurations.
7. Performs a Central Limit Theorem experiment.
8. Saves the generated CSV files and plots.

The generated results are stored in:

- `results/` — CSV files containing numerical results.
- `results/plots/` — graphical visualizations.

**Important:** Running `analysis.py` is separate from launching the dashboard. You do not need to execute it every time you open the Streamlit application.

### C. Generate the synthetic dataset

To generate the synthetic arrival dataset again, execute:

```bash
python data_generator.py
```

This runs the dataset-generation script and creates the synthetic dataset in the `data/` directory.

**Note:** Regenerating the dataset may replace the existing CSV file. The statistical analysis uses this dataset for the observed-versus-theoretical Poisson comparison.

### D. Run the test suite

To verify the simulation implementation, execute:

```bash
python -m pytest -v
```

Pytest discovers and runs the tests in `tests/test_simulation.py`.

A successful run should report all tests as passed.

### E. Deactivate the virtual environment

When you have finished working on the project, execute:

```bash
deactivate
```

This exits the virtual environment.

### Quick Command Reference

| Task | Command |
|---|---|
| Create virtual environment | `python3 -m venv .venv` |
| Activate environment (macOS/Linux) | `source .venv/bin/activate` |
| Install dependencies | `pip install -r requirements.txt` |
| Launch dashboard | `streamlit run app.py` |
| Run statistical analysis | `python analysis.py` |
| Generate synthetic dataset | `python data_generator.py` |
| Run tests | `python -m pytest -v` |
| Stop Streamlit | `Ctrl + C` |
| Deactivate environment | `deactivate` |

## 8. Sample Simulation Results

The following results were obtained using the default Normal service-time configuration and 10,000 simulated operating days.

| Counters | Average waiting time | Probability of waiting more than 10 minutes | Average utilization |
|---:|---:|---:|---:|
| 1 | 399.664 min | 98.463% | 99.552% |
| 2 | 82.381 min | 92.540% | 98.945% |
| 3 | 5.391 min | 18.270% | 87.167% |

The results indicate that one and two counters are insufficient for the default arrival and service rates. Three counters substantially reduce average waiting time and the probability of exceeding the selected waiting-time limit.

These figures are simulation estimates under the stated assumptions, not real-world service performance measurements.

## 9. Synthetic Dataset

The project includes a synthetic customer-arrival dataset at:

`data/synthetic_arrivals.csv`

The dataset is generated programmatically and is used to compare observed arrival counts with theoretical Poisson probabilities.

It does not represent real customer records or observations from an actual organisation.

See the dataset documentation for its generation method, column definitions, and statistical properties.

## 10. Results and Visualizations

The `results/` directory contains:

- Poisson distribution comparison.
- Binomial distribution experiment.
- Distribution expectation and variance.
- Staffing comparison results.
- Monte Carlo simulation results.
- Central Limit Theorem sample means.
- Waiting-time comparison plot.
- Counter-utilization plot.

## 11. Limitations

- Customer arrivals are modelled using a constant Poisson arrival rate.
- Service durations are generated from the selected theoretical distribution.
- The queue follows a first-come, first-served discipline.
- The model does not include customer abandonment, priority queues, breaks, or changing arrival rates during the day.
- Synthetic data is used instead of real operational records.
- Simulation results depend on the selected parameters and assumptions.

## 12. Author

**Ryane**

Academic project exploring probability distributions, statistical analysis, and Monte Carlo simulation using Python.
