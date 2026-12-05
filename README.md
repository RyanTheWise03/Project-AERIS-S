# AERIS-S: Adaptive Energy Rolling-Horizon Intelligent Scheduler with Stability Awareness

Official Python implementation and experimental pipeline for the **AERIS-S** framework designed for shiftable appliance scheduling in IoT-enabled smart homes.

## Repository Structure

- `src/preprocess_refit.py`: Automated 4-stage preprocessing pipeline for raw REFIT household power consumption CSV files.
- `notebooks/01_refit_preprocessing.ipynb`: Google Colab notebook used for data cleaning, hourly resampling, and statistical verification.
- `data/raw/`: Directory for raw REFIT files (`CLEAN_House*.csv`, excluded from Git tracking due to file size).
- `data/processed/`: Cleaned hourly time-series datasets (`hourly_House1.csv` to `hourly_House11.csv`).

## Dataset & Selected Households (REFIT)

Experiments are conducted using the publicly available **REFIT Electrical Load Measurements** dataset. Six households with continuous recordings and dedicated sub-metering for shiftable appliances were selected:

| Household ID | Selected Shiftable Channels | Shiftable Appliances | Valid Hours | Mean Aggregate Power (W) |
| :--- | :--- | :--- | :---: | :---: |
| **House 1** | `Appliance4, Appliance5, Appliance6` | Tumble Dryer, Washing Machine, Dishwasher | 13,555 | 481.08 |
| **House 2** | `Appliance2, Appliance3` | Washing Machine, Dishwasher | 11,470 | 458.20 |
| **House 3** | `Appliance5, Appliance6` | Dishwasher, Washing Machine | 13,124 | 682.33 |
| **House 4** | `Appliance4, Appliance5` | Washing Machine (1), Washing Machine (2) | 13,861 | 381.74 |
| **House 5** | `Appliance3, Appliance4` | Washing Machine, Dishwasher | 14,718 | 720.04 |
| **House 11** | `Appliance3, Appliance4` | Washing Machine, Dishwasher | 8,442 | 453.30 |

## Preprocessing Pipeline

1. **Quality Filtering:** Retains only valid measurements where `Issues == 0`.
2. **Hourly Resampling (`1H`):** Aggregates high-resolution sensor readings into hourly mean active power (W).
3. **Load Decomposition:** Sums selected shiftable appliance channels into `Shiftable_Total_W` and estimates residual base load via `BaseLoad_W = Aggregate - Shiftable_Total_W`.
4. **Independent Export:** Saves each household separately (`hourly_House<ID>.csv`) to prevent cross-household behavioral leakage.

## Implementation Status

- [x] **Stage 1–2:** REFIT data acquisition, quality filtering (`Issues == 0`), and hourly decomposition (`hourly_House1.csv` – `hourly_House11.csv`).
- [ ] **Stage 3:** Exponential Moving Average (EMA) base-load forecasting and $\alpha$ sensitivity evaluation.
- [ ] **Stage 4–5:** Shannon Entropy objective weighting and TOPSIS multi-criteria schedule ranking.
- [ ] **Stage 6–8:** Rolling-horizon AERIS-S scheduler with Rescheduling Stability Cost (RSC) and baseline comparisons (including MILP).
