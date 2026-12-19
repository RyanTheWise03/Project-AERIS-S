# AERIS-S: Adaptive, Stability-Aware Rolling Scheduling

## 1. Project Overview

AERIS-S is a research framework for adaptive household energy-load scheduling. It combines short-term load forecasting, multi-criteria decision-making, and rolling rescheduling to evaluate how flexible household appliances can be scheduled under time-varying electricity tariffs and operational constraints.

The framework integrates the following components:

- **Exponential Moving Average (EMA):** one-step-ahead forecasting of household base load.
- **Entropy-weighted TOPSIS:** multi-criteria ranking of feasible appliance scheduling candidates.
- **Rolling Rescheduling:** periodic reassessment of future appliance schedules based on observed forecast errors.
- **Rescheduling Stability Constraint (RSC):** a mechanism for limiting excessive changes to previously selected schedules.
- **Benchmark Evaluation:** comparison with alternative scheduling strategies and a reference MILP formulation.

The project is implemented in Python and evaluated using REFIT-derived household electricity data for six households.

## 2. Repository Structure

```text
AERIS-S/
├── data/
│   ├── all_houses_merged.csv
│   ├── all_houses_clean.csv
│   └── hourly_House3.csv
│
├── results/
│   ├── aeris_refit_hourly_decisions.csv
│   ├── aeris_refit_daily_schedules.csv
│   ├── benchmark_comparison_summary.csv
│   ├── user_profiles_comparison.csv
│   ├── sensitivity_analysis.csv
│   └── other diagnostic and experimental outputs
│
├── appliance_profiles.py
├── clean_data.py
├── config.py
├── data_validation.py
├── diagnose_data.py
├── entropy.py
├── evaluate_benchmarks.py
├── experiments.py
├── inspect_hourly.py
├── inspect_problem.py
├── inspect_results.py
├── main.py
├── prediction.py
├── rolling_scheduler.py
├── run_aeris_refit.py
├── scheduler.py
├── scheduler_old.py
├── test_*.py
├── topsis.py
├── tune_ema.py
└── requirements.txt
```

## 3. Requirements and Installation

### Software Requirements

- Python 3.10 or later
- NumPy
- pandas
- Matplotlib
- SciPy

### Install Dependencies

Clone the repository and move to its root directory:

```bash
git clone https://github.com/RyanTheWise03/Project-AERIS-S.git
cd Project-AERIS-S
```

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

The dependency versions and minimum requirements are specified in `requirements.txt`. SciPy is included because it is required by the MILP benchmark implementation.

## 4. Data Preparation

The main experiment uses the cleaned dataset:

```text
data/all_houses_clean.csv
```

The cleaning pipeline can generate this file from:

```text
data/all_houses_merged.csv
```

Run:

```bash
python clean_data.py
```

The cleaning process:

1. Converts timestamps and relevant measurements to appropriate data types.
2. Identifies inconsistent or missing aggregate and shiftable-load measurements.
3. Calculates the estimated base-load series.
4. Saves the cleaned dataset.
5. Generates a data-quality report.

The estimated base load is calculated as:

```text
BaseLoad_W = Aggregate - Shiftable_Total_W
```

Rows with missing or inconsistent measurements are excluded from base-load modelling by assigning missing values to `BaseLoad_W`.

The merged input dataset is expected to contain at least:

- `Time`
- `House`
- `Aggregate`
- `Shiftable_Total_W`
- Appliance-level measurement columns used by the project configuration.

### Data Validation

To validate the input dataset and generate dataset-level statistics, run:

```bash
python data_validation.py
```

This script checks the required columns, processes timestamps and numerical measurements, and generates:

- `results/data_quality_report.csv`
- `results/dataset_summary.csv`

## 5. Running the Experiments

All commands should be executed from the repository root.

### 5.1 Main AERIS-S Experiment

Run the main experiment using:

```bash
python run_aeris_refit.py
```

The experiment processes the configured households:

- House1
- House2
- House3
- House4
- House5
- House11

The main implementation performs EMA forecasting, initial appliance scheduling, hourly rolling evaluation, and stability-aware rescheduling.

The principal experiment parameters include:

| Parameter | Description |
|---|---|
| `ALPHA` | EMA smoothing factor |
| `DELTA` | Rolling forecast-error trigger threshold |
| `WINDOW_H` | Forecast-error evaluation window |
| `IMPROVEMENT_EPSILON` | Minimum required scheduling improvement |
| `MAX_RSC` | Maximum permitted rescheduling stability measure |

The main experiment saves two CSV files:

- `results/aeris_refit_hourly_decisions.csv`
- `results/aeris_refit_daily_schedules.csv`

The hourly decision file contains forecasting, trigger, acceptance, improvement, and stability information.

The daily schedule file contains the resulting appliance start times and scheduling statuses.

### 5.2 Benchmark Evaluation

Run:

```bash
python evaluate_benchmarks.py
```

The benchmark implementation compares the following strategies:

1. No-Schedule
2. Cheapest-Slot
3. Static-TOPSIS
4. Rolling-No-Stability
5. AERIS-S
6. MILP

The benchmark also evaluates three illustrative user-weight profiles:

- Cost-Oriented
- Comfort-Oriented
- Balanced

Additionally, a sensitivity analysis is performed using different values of the rolling trigger threshold (`delta`).

The benchmark generates:

- `results/benchmark_comparison_summary.csv`
- `results/user_profiles_comparison.csv`
- `results/sensitivity_analysis.csv`

The benchmark uses the final 20% of each loaded household series as its test segment and evaluates complete 24-hour blocks within that segment.

**Benchmark implementation note:** The benchmark script contains its own scheduling and rolling-evaluation implementation. Its results should therefore be interpreted as comparisons between the strategies implemented in that script, rather than as a direct execution of every component of the main experiment runner.

The MILP formulation is a reference optimization benchmark with a different objective formulation from the entropy-weighted TOPSIS approach. It is not mathematically identical to the complete AERIS-S formulation.

### 5.3 Starter Pipeline

Run:

```bash
python main.py
```

This script provides a starter demonstration of data validation, appliance-profile extraction, EMA forecasting, and synthetic scheduling.

Its demonstration outputs should not be confused with the main REFIT experiment.

## 6. Testing

The repository includes individual component tests.

Run the tests from the project root, for example:

```bash
python test_entropy.py
python test_topsis.py
python test_scheduler.py
python test_rolling.py
python test_clean_ema.py
```

These scripts provide focused checks of individual components and are intended as lightweight tests rather than a complete end-to-end validation suite.

## 7. Methodological Overview

The AERIS-S workflow consists of the following stages:

1. **Data Preparation:** construct an estimated base-load series from aggregate consumption and selected appliance measurements.
2. **Load Forecasting:** generate one-step-ahead base-load forecasts using EMA.
3. **Initial Scheduling:** generate feasible appliance start-time candidates and rank them using entropy-weighted TOPSIS.
4. **Rolling Monitoring:** compare observed load with forecast values and evaluate whether rescheduling should be triggered.
5. **Stability-Aware Rescheduling:** assess candidate schedules using improvement and rescheduling-stability conditions.
6. **Performance Evaluation:** evaluate scheduling outcomes using energy cost, peak-to-average ratio (PAR), load ramp, preference deviation, rescheduling activity, and execution time.

For implementation details, refer to:

- `prediction.py`
- `entropy.py`
- `topsis.py`
- `scheduler.py`
- `rolling_scheduler.py`
- `run_aeris_refit.py`
- `evaluate_benchmarks.py`

## 8. Assumptions and Limitations

The following assumptions should be considered when interpreting the experimental results:

- Appliance operating windows, preferred start times, preference weights, and time-of-use tariffs are simulation assumptions rather than directly measured REFIT user preferences.
- The base-load series is estimated by subtracting selected shiftable-appliance consumption from aggregate household consumption. It is not a direct measurement of every non-shiftable household load.
- Appliance power and operating durations are model estimates. Hourly measurements cannot fully represent the internal power phases of appliance cycles.
- The benchmark MILP uses a different objective formulation from the AERIS-S multi-criteria scheduling method.
- The scheduling procedure includes heuristic and greedy decision-making components and does not guarantee global optimality.
- Execution time depends on hardware, software versions, input size, and the measurement procedure.
- Experimental results should be associated with the exact code version, input data, and parameter configuration used to generate them.

## 9. Reproducibility

For reproducible experiments:

1. Record the Python and dependency versions.
2. Keep the input dataset and household selection consistent across experiments.
3. Record the parameter values used in each experiment.
4. Regenerate result files from the corresponding scripts.
5. Verify that reported numerical results match the generated outputs.
6. Record the Git commit hash associated with the experimental results.

## 10. Citation

If this repository is used in academic work, please cite the associated AERIS-S research paper once its bibliographic details and publication status have been finalized.

Until then, the repository URL and the exact commit or release used can be cited.

Repository: https://github.com/RyanTheWise03/Project-AERIS-S

## 11. Contact

For questions, bug reports, or suggestions, please use the GitHub Issues section of this repository.
