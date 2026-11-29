# Mathematical Foundations of the Queue Simulation

## 1. Introduction

This project applies probability theory, statistical distributions, queueing concepts, and Monte Carlo simulation to study customer waiting times in a service facility.

The model represents an eight-hour operating day in which customers arrive randomly and are served by one or more service counters.

The primary objective is to understand how the number of service counters affects:

- Average customer waiting time.
- Probability of exceeding a specified waiting-time limit.
- Counter idle time.
- Counter utilization.

The mathematical model uses a Poisson distribution for customer arrivals and either a Normal or Uniform distribution for service durations.

The project also includes a supplementary Binomial experiment and a Central Limit Theorem (CLT) experiment.

---

## 2. Random Variables

A random variable is a numerical quantity whose value depends on the outcome of a random experiment.

Random variables are broadly classified into two categories.

### 2.1 Discrete Random Variables

A discrete random variable takes countable values.

For example:

$$
X \in \{0,1,2,3,\ldots\}
$$

In this project, the number of customers arriving during a 15-minute interval is a discrete random variable.

An interval may contain 5, 8, 12, or another non-negative integer number of customer arrivals.

### 2.2 Continuous Random Variables

A continuous random variable can take any value within a specified range.

For example, a service duration could be:

$$
S = 4.5 \text{ minutes}
$$

Service duration is modelled as a continuous random variable because it can take fractional values.

The project uses Normal and Uniform distributions to generate service durations.

---

## 3. Poisson Distribution — Customer Arrivals

### 3.1 Concept

The Poisson distribution models the number of times an event occurs within a fixed interval of time or space.

It is commonly used when events occur independently at a constant average rate.

In this project:

- Each interval is 15 minutes long.
- The theoretical average is 8 customer arrivals per interval.
- There are 32 intervals in one operating day.

The number of arrivals in interval \(i\) is represented by:

$$
N_i \sim \operatorname{Poisson}(\lambda)
$$

Where:

- \(N_i\) = Number of arrivals in interval \(i\).
- \(\lambda\) = Expected number of arrivals per interval.

The default arrival rate is:

$$
\lambda = 8
$$

### 3.2 Probability Mass Function

The probability mass function (PMF) gives the probability of observing exactly \(k\) arrivals.

$$
P(N=k)=\frac{e^{-\lambda}\lambda^k}{k!}
$$

Where:

- \(k\) = Number of arrivals.
- \(\lambda\) = Expected number of arrivals.
- \(e\) = Euler's number, approximately 2.71828.
- \(k!\) = Factorial of \(k\).

For the project's default arrival rate:

$$
P(N=k)=\frac{e^{-8}8^k}{k!}
$$

For example, the probability of exactly 8 arrivals is:

$$
P(N=8)=\frac{e^{-8}8^8}{8!}
$$

### 3.3 Expected Value and Variance

For a Poisson random variable:

$$
E[N]=\lambda
$$

$$
\operatorname{Var}(N)=\lambda
$$

Therefore:

$$
E[N]=8
$$

$$
\operatorname{Var}(N)=8
$$

The standard deviation is:

$$
\sigma=\sqrt{\lambda}=\sqrt{8}
$$

$$
\sigma\approx 2.828
$$

This means that the expected number of arrivals is 8 per 15-minute interval, but the actual number can vary.

### 3.4 Implementation

NumPy generates arrival counts using:

```python
arrivals = rng.poisson(
    lam=ARRIVAL_RATE,
    size=TOTAL_INTERVALS
)
```

The parameters mean:

- `lam`: Expected number of arrivals per interval.
- `size`: Number of random observations to generate.

After generating the arrival counts, the simulation generates individual arrival timestamps uniformly within their corresponding 15-minute intervals.

The timestamps are then sorted chronologically before the queue simulation begins.

This approach is consistent with a homogeneous Poisson arrival process: conditional on the number of arrivals in an interval, the arrival times are uniformly distributed within that interval.

### 3.5 Comparing Observed and Theoretical Probabilities

The synthetic dataset contains 32 interval-level observations.

The observed relative frequency of an arrival count \(k\) is:

$$
P_{\text{observed}}(N=k)
=
\frac{\text{Number of intervals with }k\text{ arrivals}}
{\text{Total number of intervals}}
$$

The theoretical probability is calculated using the Poisson PMF.

The two distributions are compared graphically to demonstrate how a finite random sample relates to its theoretical probability distribution.

The observed frequencies do not need to match the theoretical probabilities exactly because of sampling variation.

---

## 4. Normal Distribution — Service Durations

### 4.1 Concept

The Normal distribution is a continuous probability distribution with a symmetric, bell-shaped probability density curve.

It is defined by two parameters:

- Mean \(\mu\): The centre of the distribution.
- Standard deviation \(\sigma\): The spread of the distribution.

The service duration is modelled as:

$$
S\sim N(\mu,\sigma^2)
$$

The default parameters are:

$$
\mu=5
$$

$$
\sigma=1.5
$$

Therefore:

$$
S\sim N(5,1.5^2)
$$

### 4.2 Probability Density Function

The Normal probability density function (PDF) is:

$$
f(x)=
\frac{1}{\sigma\sqrt{2\pi}}
e^{-\frac{(x-\mu)^2}{2\sigma^2}}
$$

Where:

- \(x\) = A possible service duration.
- \(\mu\) = Mean service duration.
- \(\sigma\) = Standard deviation.

### 4.3 Expected Value and Variance

For a Normal random variable:

$$
E[S]=\mu
$$

$$
\operatorname{Var}(S)=\sigma^2
$$

For the default configuration:

$$
E[S]=5
$$

$$
\operatorname{Var}(S)=1.5^2=2.25
$$

The standard deviation is 1.5 minutes.

### 4.4 Implementation

The simulation generates service durations using NumPy's Normal random number generator.

A Normal distribution can generate zero or negative values. However, a service duration cannot be zero or negative.

Therefore, the simulation rejects and resamples non-positive service durations.

This produces a positive-truncated Normal sampling procedure.

An important mathematical distinction is that the accepted service durations do not have exactly the same theoretical mean and variance as the original unrestricted Normal distribution.

The values below describe the underlying Normal distribution before rejection and resampling:

$$
\mu=5,\qquad \sigma^2=2.25
$$

---

## 5. Uniform Distribution — Alternative Service Durations

### 5.1 Concept

The Uniform distribution models a continuous random variable for which all values within a specified interval have equal probability density.

It is represented as:

$$
S\sim U(a,b)
$$

Where:

- \(a\) = Minimum possible service duration.
- \(b\) = Maximum possible service duration.

The project's default parameters are:

$$
a=3,\qquad b=7
$$

Therefore:

$$
S\sim U(3,7)
$$

### 5.2 Probability Density Function

The probability density function is:

$$
f(x)=
\begin{cases}
\frac{1}{b-a}, & a\leq x\leq b\\
0, & \text{otherwise}
\end{cases}
$$

For the default range:

$$
f(x)=\frac{1}{7-3}=\frac{1}{4}
$$

within the interval from 3 to 7 minutes.

### 5.3 Expected Value

The expected value of a Uniform random variable is:

$$
E[S]=\frac{a+b}{2}
$$

Substituting the project parameters:

$$
E[S]=\frac{3+7}{2}
$$

$$
E[S]=5
$$

### 5.4 Variance

The variance is:

$$
\operatorname{Var}(S)=\frac{(b-a)^2}{12}
$$

Substituting:

$$
\operatorname{Var}(S)=\frac{(7-3)^2}{12}
$$

$$
=\frac{16}{12}
$$

$$
\operatorname{Var}(S)\approx 1.3333
$$

### 5.5 Implementation

The Uniform distribution is generated using NumPy's uniform random number generator with the configured minimum and maximum service durations.

This provides an alternative service-time model that can be compared with the Normal distribution.

Unlike the Normal model, the configured Uniform distribution always generates values between 3 and 7 minutes.

---

## 6. Binomial Distribution — Supplementary Experiment

### 6.1 Concept

The Binomial distribution models the number of successes in a fixed number of independent trials, where each trial has the same probability of success.

It is represented as:

$$
X\sim B(n,p)
$$

Where:

- \(n\) = Number of trials.
- \(p\) = Probability of success in one trial.
- \(X\) = Number of successes.

The project's supplementary example uses:

$$
n=10,\qquad p=0.2
$$

### 6.2 Probability Mass Function

The probability of exactly \(k\) successes is:

$$
P(X=k)=
\binom{n}{k}p^k(1-p)^{n-k}
$$

The combination term is:

$$
\binom{n}{k}=\frac{n!}{k!(n-k)!}
$$

### 6.3 Expected Value

For a Binomial random variable:

$$
E[X]=np
$$

Therefore:

$$
E[X]=10(0.2)=2
$$

### 6.4 Variance

The variance is:

$$
\operatorname{Var}(X)=np(1-p)
$$

Therefore:

$$
\operatorname{Var}(X)=10(0.2)(0.8)
$$

$$
\operatorname{Var}(X)=1.6
$$

### 6.5 Role in This Project

The Binomial experiment is included as a supplementary demonstration of a discrete probability distribution.

It is not used to generate customer arrivals or determine queue waiting times.

---

## 7. Expected Value and Variance

### 7.1 Expected Value

The expected value is the theoretical long-run average of a random variable.

For a discrete random variable:

$$
E[X]=\sum_x xP(X=x)
$$

For a continuous random variable:

$$
E[X]=\int_{-\infty}^{\infty}xf(x)\,dx
$$

Expected value describes the central tendency of a probability distribution.

### 7.2 Variance

Variance measures how far the values of a random variable are spread around its expected value.

It is defined as:

$$
\operatorname{Var}(X)=E[(X-\mu)^2]
$$

An equivalent expression is:

$$
\operatorname{Var}(X)=E[X^2]-(E[X])^2
$$

A larger variance indicates greater dispersion around the expected value.

### 7.3 Distribution Summary

| Distribution | Parameters | Expected value | Variance |
|---|---|---:|---:|
| Poisson | \(\lambda=8\) | 8 | 8 |
| Normal | \(\mu=5,\ \sigma=1.5\) | 5 | 2.25 |
| Uniform | \(a=3,\ b=7\) | 5 | 1.3333 |
| Binomial | \(n=10,\ p=0.2\) | 2 | 1.6 |

**Note:** The Normal values refer to the underlying unrestricted Normal distribution before non-positive service durations are rejected and resampled.

---

## 8. Queueing Model and FCFS Scheduling

### 8.1 First-Come, First-Served

The simulation uses the First-Come, First-Served (FCFS) scheduling discipline.

Customers are considered in chronological arrival order. Customers who arrive earlier are considered for service before customers who arrive later.

### 8.2 Mathematical Notation

The following symbols describe the queueing process:

| Symbol | Meaning |
|---|---|
| \(A_j\) | Arrival time of customer \(j\) |
| \(S_j\) | Service duration of customer \(j\) |
| \(R_k\) | Next available time of counter \(k\) |
| \(B_j\) | Service start time of customer \(j\) |
| \(W_j\) | Waiting time of customer \(j\) |

All time values are measured in minutes from the beginning of the operating day.

### 8.3 Selecting a Counter

Suppose the system has \(m\) counters.

Each counter has a next available time:

$$
R_1,R_2,\ldots,R_m
$$

For each arriving customer, the simulation selects the counter with the earliest available time.

The selected counter is:

$$
k=\underset{1\leq r\leq m}{\operatorname{argmin}}\ R_r
$$

Here, \(k\) is the index of the selected counter.

### 8.4 Service Start Time

The service start time of customer \(j\) is:

$$
B_j=\max(A_j,R_k)
$$

There are two possible situations:

1. If the selected counter is already available when the customer arrives, service begins immediately.
2. If the selected counter is occupied, the customer waits until it becomes available.

### 8.5 Waiting Time

The waiting time is:

$$
W_j=B_j-A_j
$$

If the customer receives immediate service:

$$
W_j=0
$$

If the customer has to wait:

$$
W_j>0
$$

### 8.6 Service Completion and Counter Availability

After service begins, the customer requires \(S_j\) minutes of service.

The selected counter's next available time is updated to:

$$
R_k=B_j+S_j
$$

This process continues for every customer in chronological arrival order.

**Example**

Suppose a customer arrives at minute 12 and the selected counter becomes available at minute 15.

The service start time is:

$$
B_j=\max(12,15)=15
$$

The waiting time is:

$$
W_j=15-12=3\text{ minutes}
$$

If the service duration is 5 minutes, the counter becomes available again at:

$$
R_k=15+5=20
$$

This illustrates how the simulation calculates waiting time and updates counter availability.

---

## 9. Performance Measures

### 9.1 Average Waiting Time

For \(n\) customers, average waiting time is:

$$
\overline{W}=\frac{1}{n}\sum_{j=1}^{n}W_j
$$

A lower average waiting time indicates that customers spend less time waiting before receiving service.

### 9.2 Probability of Exceeding the Waiting-Time Limit

Let \(L\) be the maximum acceptable waiting time.

The project uses a default limit of:

$$
L=10\text{ minutes}
$$

The estimated probability of exceeding this limit is:

$$
\widehat{P(W>L)}
=
\frac{\sum_{j=1}^{n}I(W_j>L)}{n}
$$

Where the indicator function is:

$$
I(W_j>L)=
\begin{cases}
1, & W_j>L\\
0, & W_j\leq L
\end{cases}
$$

The result can be expressed as a percentage:

$$
\text{Exceedance percentage}
=
\widehat{P(W>L)}\times100
$$

The project uses a strict greater-than comparison. A customer who waits exactly 10 minutes is therefore not counted as exceeding the limit.

### 9.3 Counter Busy Time

A counter is busy while it is serving a customer.

The operating day has:

$$
T=8\times60=480\text{ minutes}
$$

For a counter \(k\), the simulation counts only the portion of its service time that overlaps with the operating period.

If a service starts at \(B_j\) and finishes at \(B_j+S_j\), its busy time within the operating period is:

$$
\max\left(0,\min(B_j+S_j,T)-B_j\right)
$$

The total busy time is calculated by summing the relevant service-time overlaps for all customers assigned to that counter.

### 9.4 Counter Utilization

Counter utilization measures the proportion of available operating time spent serving customers.

For \(m\) counters:

$$
\text{Utilization}
=
\frac{\text{Total busy counter time}}{mT}\times100
$$

A utilization value close to 100% indicates that counters are busy for almost the entire operating period.

High utilization can indicate insufficient service capacity when customer arrivals are frequent.

### 9.5 Counter Idle Time

Idle time is the portion of the operating period during which a counter is not serving a customer.

For an individual counter:

$$
\text{Idle time}=T-\text{Busy time}
$$

For \(m\) counters, average idle time per counter is:

$$
\text{Average idle time per counter}
=
\frac{\text{Total idle time across counters}}{m}
$$

The simulation measures utilization and idle time within the 480-minute operating period.

Customers who arrive before closing can still be served after the operating period ends. Their service time after closing is not counted as operating-period busy time.

---

## 10. Monte Carlo Simulation

### 10.1 Concept

Monte Carlo simulation is a computational technique that uses repeated random sampling to estimate the behaviour of a system.

Instead of calculating every possible outcome analytically, the system is simulated many times using random inputs.

### 10.2 Application in This Project

The default statistical analysis simulates 10,000 operating days.

For each simulated day:

1. Generate customer arrival counts using the Poisson distribution.
2. Generate arrival timestamps within the 15-minute intervals.
3. Generate service durations using the selected distribution.
4. Sort customers by arrival time.
5. Simulate the FCFS queue.
6. Calculate waiting times and counter performance.
7. Repeat the experiment for one, two, and three counters.

The same generated arrivals and service durations are reused across the counter configurations within a simulated day.

This provides a fair comparison because each staffing configuration experiences the same customer demand and service requirements.

### 10.3 Estimating Average Waiting Time

Suppose \(D\) simulated days contain a total of \(N\) customers.

The customer-weighted average waiting time is:

$$
\widehat{E[W]}
=
\frac{\text{Total waiting time across all customers}}
{\text{Total number of customers}}
$$

Equivalently:

$$
\widehat{E[W]}
=
\frac{
\displaystyle\sum_{d=1}^{D}\sum_{j=1}^{n_d}W_{d,j}
}{
\displaystyle\sum_{d=1}^{D}n_d
}
$$

Where:

- \(D\) = Number of simulated days.
- \(n_d\) = Number of customers on simulated day \(d\).
- \(W_{d,j}\) = Waiting time of customer \(j\) on day \(d\).

This is different from taking an unweighted average of daily average waiting times when daily customer counts differ.

Customer weighting ensures that every customer contributes equally to the overall average.

### 10.4 Estimating Exceedance Probability

The Monte Carlo estimate of the probability of exceeding the waiting-time limit is:

$$
\widehat{P(W>L)}
=
\frac{\text{Total customers waiting longer than }L}
{\text{Total simulated customers}}
$$

Repeated simulation provides an empirical estimate of queue performance under the selected assumptions.

### 10.5 Random Seed

The project uses a fixed random seed of 42 for reproducibility.

A fixed seed allows the same random sequence to be generated again under the same configuration and compatible software implementation.

This makes it easier to test, debug, and compare simulation results.

---

## 11. Central Limit Theorem

### 11.1 Concept

The Central Limit Theorem (CLT) states that the distribution of sample means approaches a Normal distribution as the sample size increases, provided the underlying observations satisfy suitable conditions, including independence and finite variance.

If a population has mean \(\mu\) and variance \(\sigma^2\), the sample mean for a sample of size \(n\) has:

$$
E[\overline{X}]=\mu
$$

$$
\operatorname{Var}(\overline{X})=\frac{\sigma^2}{n}
$$

For sufficiently large \(n\), its distribution is approximately:

$$
\overline{X}
\approx
N\left(\mu,\frac{\sigma^2}{n}\right)
$$

The standard deviation of the sample mean is:

$$
\sigma_{\overline{X}}=\frac{\sigma}{\sqrt{n}}
$$

This is also called the standard error of the mean.

### 11.2 Application in This Project

The CLT experiment uses the daily average waiting times obtained from the Monte Carlo simulation for three counters.

The experiment follows these steps:

1. Simulate 10,000 operating days.
2. Record the average customer waiting time for each day.
3. Divide the daily observations into consecutive groups of 30 days.
4. Calculate the mean waiting time for each group.
5. Plot the distribution of the resulting group means.

The number of complete groups is:

$$
\left\lfloor\frac{10000}{30}\right\rfloor=333
$$

The final 10 observations are not included in these complete groups.

### 11.3 Interpretation

Each group mean is calculated from 30 daily average waiting-time observations.

The group means generally exhibit less variation than individual daily averages because averaging reduces variability.

For a group size of 30:

$$
\sigma_{\overline{X}}=\frac{\sigma}{\sqrt{30}}
$$

The simulation produced the following summary:

| Measure | Result |
|---|---:|
| Individual simulated days | 10,000 |
| Days per group | 30 |
| Number of sample means | 333 |
| Mean of sample means | 5.390 minutes |
| Standard deviation of sample means | 0.617 minutes |

The standard deviation of 0.617 minutes is the observed standard deviation of the 333 generated group means.

The CLT experiment illustrates how the distribution of averages becomes more concentrated and can approach a bell-shaped distribution.

The CLT does not state that the original daily waiting-time observations themselves must be Normally distributed.

---

## 12. Interpretation of the Staffing Results

The default analysis produced the following results over 10,000 simulated days:

| Counters | Average waiting time | Probability of waiting more than 10 minutes | Average utilization |
|---:|---:|---:|---:|
| 1 | 399.664 min | 98.463% | 99.552% |
| 2 | 82.381 min | 92.540% | 98.945% |
| 3 | 5.391 min | 18.270% | 87.167% |

The results show a substantial improvement when increasing the number of counters from two to three.

### 12.1 Calculating the Arrival Rate

The theoretical average is 8 customers per 15-minute interval.

There are four 15-minute intervals in an hour.

Therefore, the hourly arrival rate is:

$$
\lambda=\frac{8\times60}{15}
$$

$$
\lambda=32\text{ customers per hour}
$$

### 12.2 Calculating Service Capacity

The mean service time is 5 minutes.

One counter can theoretically serve:

$$
\mu=\frac{60}{5}
$$

$$
\mu=12\text{ customers per hour}
$$

Here, \(\mu\) represents the average service rate of one counter.

### 12.3 Offered Workload

The offered workload is calculated using:

$$
a=\lambda E[S]
$$

The arrival rate must be expressed per hour and the mean service time in hours.

Therefore:

$$
a=32\times\frac{5}{60}
$$

$$
a\approx2.667
$$

This means the average demand corresponds to approximately 2.667 continuously busy counters.

### 12.4 Approximate Utilization

For \(m\) identical counters, the approximate utilization under a stable, constant-rate model is:

$$
\rho=\frac{\lambda E[S]}{m}
$$

For one counter:

$$
\rho=\frac{2.667}{1}=2.667
$$

$$
\rho\approx266.7\%
$$

For two counters:

$$
\rho=\frac{2.667}{2}=1.3335
$$

$$
\rho\approx133.3\%
$$

For three counters:

$$
\rho=\frac{2.667}{3}=0.889
$$

$$
\rho\approx88.9\%
$$

The first two configurations have average demand exceeding their theoretical service capacity.

Three counters provide enough average capacity for the default arrival and service rates.

**Important distinction:** Utilization cannot physically exceed 100%. Values above 100% in this calculation indicate that the offered workload exceeds the available service capacity. They are capacity ratios, not physically achievable counter utilization percentages.

The approximate formula assumes a stable system with constant arrival and service rates. It is a theoretical capacity comparison, not the exact finite-day utilization calculated by the simulation.

The simulated utilization for three counters is 87.167%, rather than exactly 88.9%, because the simulation uses finite operating days, random arrivals, random service durations, and operating-period boundaries.

---

## 13. Model Assumptions and Limitations

The simulation is based on the following assumptions:

1. Customer arrivals follow a Poisson distribution with a constant expected rate of 8 arrivals per 15-minute interval.
2. Individual arrival timestamps are sampled uniformly within their corresponding intervals.
3. Service durations follow either a Normal or Uniform distribution.
4. Non-positive Normal service durations are rejected and resampled.
5. Customers are served using the FCFS discipline.
6. Each counter serves one customer at a time.
7. A customer is assigned to the counter with the earliest available time.
8. The model does not include customer abandonment, priority service, staff breaks, or equipment failures.
9. The arrival rate does not vary by time of day.
10. The simulation uses synthetic data rather than real operational records.

The model also treats the operating day as an eight-hour period for utilization and idle-time calculations. Customers who arrive before closing can still complete service after the operating period ends.

The model is intended for academic demonstration of probability and statistical simulation. Its results should not be treated as operational predictions without validation against real-world data.

---

## 14. Conclusion

The project demonstrates how probability distributions and Monte Carlo simulation can be applied to a practical queue-management problem.

The Poisson distribution models customer arrivals, while Normal and Uniform distributions provide alternative models for service durations.

The FCFS queue simulation calculates customer waiting times, counter idle time, and utilization.

Repeating the simulation over many operating days provides empirical estimates of overall queue performance.

The supplementary Binomial experiment demonstrates another discrete probability distribution, while the CLT experiment illustrates the behaviour of averages across repeated samples.

The results show how mathematical modelling can support staffing comparisons and help explain the relationship between arrival demand, service capacity, and customer waiting time.