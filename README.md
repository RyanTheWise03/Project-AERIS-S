# AERIS-S: Adaptive, Stability-Aware Rolling Scheduling

AERIS-S is a research prototype for household energy-load scheduling. The project combines one-step-ahead exponential moving average (EMA) forecasting, entropy-weighted TOPSIS candidate selection, and a rolling rescheduling mechanism with a stability constraint.

The repository contains the implementation scripts, data-preparation utilities, benchmark evaluation code, and example result files used during the study.

> **Research and reproducibility note.** This repository contains experimental code. Appliance operating windows, preferred start times, time-of-use (TOU) prices, and some appliance power/duration profiles are simulation assumptions or estimates; they are not all directly measured user preferences or complete appliance-cycle measurements in REFIT. See [Assumptions and limitations](#assumptions-and-limitations) before interpreting results.

## Repository structure

```text
AERIS-S/
├── data/
│   ├── all_houses_merged.csv       # Input used by the cleaning pipeline
│   ├── all_houses_clean.csv        # Cleaned data used by the REFIT runner
│   └── hourly_House*.csv           # Optional per-house hourly inputs for benchmarks
├── results/                        # Generated tables, schedules, and diagnostic outputs
├── appliance_profiles.py           # Initial appliance profile extraction
├── clean_data.py                   # Data cleaning and BaseLoad_W construction
├── config.py                       # Starter/demo configuration and appliance mapping
├── data_validation.py              # Input loading and validation
├── diagnose_data.py                # Data diagnostics
├── entropy.py                      # Entropy weighting
├── evaluate_benchmarks.py          # Baseline, user-profile, sensitivity, and MILP comparison
├── experiments.py                  # Demonstration experiment utilities
├── main.py                         # Starter pipeline / smoke test
├── prediction.py                   # EMA forecasting and evaluation helpers
├── rolling_scheduler.py             # Rolling rescheduling logic
├── run_aeris_refit.py               # Main AERIS-S experiment on REFIT-derived data
├── scheduler.py                     # Candidate generation and TOPSIS scheduling
├── topsis.py                        # TOPSIS ranking
├── tune_ema.py                      # EMA parameter tuning utility
├── test_*.py                        # Focused tests / smoke tests
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10 or later is recommended.
- Install the Python packages listed below. `scipy` is required by the MILP benchmark script.

```bash
python -m pip install -r requirements.txt scipy
```

The current `requirements.txt` lists NumPy, pandas, and Matplotlib. SciPy is additionally required by `evaluate_benchmarks.py` for the MILP solver.

## Data preparation

The main REFIT experiment expects the cleaned file:

```text
data/all_houses_clean.csv
```

To regenerate it from the merged input, place `all_houses_merged.csv` in `data/` and run:

```bash
python clean_data.py
```

The cleaning script writes `data/all_houses_clean.csv` and `results/data_quality_report.csv`. It derives the estimated non-shiftable/base-load series as:

```text
BaseLoad_W = Aggregate - Shiftable_Total_W
```

Rows with missing aggregate/shiftable values or shiftable consumption exceeding aggregate consumption by more than the script's tolerance are excluded from BaseLoad_W by setting it to missing.

The merged input is expected to contain at least the following fields:

- `Time`
- `House`
- `Aggregate`
- `Shiftable_Total_W`
- appliance-level columns referenced by the mapping in `config.py`

Alternatively, the benchmark script can load individual files named `data/hourly_House1.csv`, `data/hourly_House2.csv`, etc. If those files are absent, it attempts to use `all_houses_clean.csv` (or `all_houses_merged.csv`) and derive the base load.

**Data access and licensing:** REFIT is an external dataset. Obtain it from its official provider and comply with its access terms and licence. Do not publish raw data files in this repository unless redistribution is explicitly permitted. If the data cannot be redistributed, upload the code and provide instructions for obtaining the data separately.

## Running the experiments

Run commands from the repository root.

### 1. Main AERIS-S experiment

```bash
python run_aeris_refit.py
```

This script runs the AERIS-S workflow for the configured households and writes detailed hourly decisions, daily schedules, and household summaries to `results/`. The experiment configuration is defined near the beginning of `run_aeris_refit.py`, including:

- EMA smoothing factor (`ALPHA`)
- rolling trigger threshold (`DELTA`)
- rolling forecast window (`WINDOW_H`)
- minimum TOPSIS improvement (`IMPROVEMENT_EPSILON`)
- rolling stability limit (`MAX_RSC`)

### 2. Benchmark comparison

```bash
python evaluate_benchmarks.py
```

The benchmark script evaluates the following strategies:

- `No-Schedule`
- `Cheapest-Slot`
- `Static-TOPSIS`
- `Rolling-No-Stability`
- `AERIS-S`
- `MILP` (reference mixed-integer linear programming formulation)

It also evaluates three illustrative user-weight profiles and performs a delta-threshold sensitivity run. Outputs are saved under `results/`, including:

- `benchmark_comparison_summary.csv`
- `user_profiles_comparison.csv`
- `sensitivity_analysis.csv`

The benchmark implementation uses the final 20% of each loaded household series as its test segment (`test_start = int(0.8 * len(base))`). The reported benchmark values are averages over complete 24-hour blocks in that segment. Check the code and the generated outputs when reproducing or reporting any numerical result.

**Important:** The MILP formulation is a reference benchmark with its own weighted objective and constraints. It is not mathematically identical to the entropy-TOPSIS multi-criteria selection used by AERIS-S. Comparisons should therefore be interpreted as comparisons between implemented approaches, not as proof that both methods solve an identical optimization problem.

### 3. Starter pipeline and smoke tests

```bash
python main.py
```

`main.py` is a starter/demo pipeline. It validates data, extracts initial appliance profiles, runs an EMA example, and attempts a synthetic scheduler demonstration. Its demonstration output should not be confused with the main REFIT experiment output from `run_aeris_refit.py`.

Run the component checks individually from the repository root, for example:

```bash
python test_entropy.py
python test_topsis.py
python test_scheduler.py
python test_rolling.py
python test_clean_ema.py
```

These scripts use assertions and print their results; they are lightweight component checks, not a substitute for reproducing the full experiments.

## Output files

The `results/` directory may contain generated files such as:

| File | Description |
|---|---|
| `aeris_refit_hourly_decisions.csv` | Hourly forecasting/rolling decision records |
| `aeris_refit_daily_schedules.csv` | Daily schedules produced by the REFIT experiment |
| `aeris_refit_house_summary.csv` | Household-level summary generated by the runner |
| `benchmark_comparison_summary.csv` | Average metrics for benchmark strategies |
| `user_profiles_comparison.csv` | Results under the illustrative user-weight profiles |
| `sensitivity_analysis.csv` | Results for the configured delta values |
| `dataset_summary.csv` | Dataset summary |
| `data_quality_report.csv` | Data-quality counts from cleaning |
| `appliance_profiles_initial.csv` | Initial estimated appliance profiles |

Exact output files depend on which scripts have been run. Re-run the relevant script to regenerate its outputs.

## Method overview

1. **Data preparation:** construct an estimated base-load series from aggregate consumption and the selected shiftable-appliance measurements.
2. **Forecasting:** generate one-step-ahead base-load forecasts using EMA.
3. **Initial scheduling:** generate feasible appliance start-time candidates and rank them using entropy-weighted TOPSIS with user preference weights.
4. **Rolling operation:** monitor forecast deviations and reconsider future appliance start times when the rolling trigger is activated.
5. **Stability screening:** accept a revised schedule only when the implemented improvement and rescheduling-stability conditions are satisfied.
6. **Evaluation:** compare the implemented scheduling strategies using cost, peak-to-average ratio (PAR), load ramp, preference deviation, rescheduling activity, and execution time, as available in each output.

For the exact mathematical definitions and implementation details, consult `scheduler.py`, `rolling_scheduler.py`, `run_aeris_refit.py`, and `evaluate_benchmarks.py`.

## Assumptions and limitations

- REFIT provides measured household electricity data, but it does not directly provide the synthetic TOU tariff, user preferred start times, preference weights, or all operating-window assumptions used here.
- The base-load series is an estimate obtained by subtracting selected shiftable-appliance consumption from aggregate consumption. It should not be described as a direct measurement of every non-shiftable household load.
- Appliance power and duration values are estimates derived for the scheduling model. Hourly data cannot fully represent the internal power phases of an appliance cycle; higher-frequency data would be needed for more detailed cycle modelling.
- The benchmark MILP uses a different objective formulation from AERIS-S and does not include every AERIS-S criterion/constraint. Treat it as a reference benchmark, not an identical reformulation.
- Runtime depends on hardware, software versions, input size, and timing scope. Report the measurement protocol alongside runtime comparisons.
- The scheduling implementation is heuristic/greedy in parts and does not guarantee a globally optimal schedule.
- Experimental results should be reported only after verifying that the input files, code version, and generated CSVs correspond to the same experiment.

## Reproducibility checklist

Before publishing results or submitting the repository with a paper:

1. Record the Python and package versions.
2. State the source and version of the REFIT data and how it can be accessed.
3. Keep the experiment parameters and household selection unchanged between reported runs, or document every change.
4. Regenerate the result CSVs from the scripts and check that the reported paper values match them.
5. Do not commit credentials, private data, temporary files, or REFIT data unless redistribution is permitted.
6. Include the commit hash (or release tag) corresponding to the code used for the paper.

## Citation

If you use this repository, please cite the associated AERIS-S paper once its bibliographic details and publication status are finalized. Until then, cite the repository URL and the exact commit or release used in your work.

## Contact

For questions about the implementation or reproducibility, please open a GitHub issue in this repository.
