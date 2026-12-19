
import pandas as pd
import numpy as np

decisions = pd.read_csv(
    "results/aeris_refit_hourly_decisions.csv"
)

schedules = pd.read_csv(
    "results/aeris_refit_daily_schedules.csv"
)

# Convert boolean columns safely
for col in ["Triggered", "Accepted"]:
    if decisions[col].dtype == object:
        decisions[col] = (
            decisions[col]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({
                "true": True,
                "false": False
            })
        )

print("\n1. OVERALL RESULTS")
print("==================")

total = len(decisions)
triggered = int(decisions["Triggered"].sum())
accepted = int(decisions["Accepted"].sum())

print("Total hourly decisions:", total)
print("Triggered decisions:", triggered)
print("Accepted decisions:", accepted)

print(
    "Trigger rate:",
    round(100 * triggered / total, 2), "%"
)

print(
    "Acceptance rate among all hours:",
    round(100 * accepted / total, 2), "%"
)

print(
    "Acceptance rate among triggers:",
    round(
        100 * accepted / triggered, 2
    ) if triggered else 0,
    "%"
)

print("\n2. RESULTS BY HOUSE")
print("===================")

by_house = decisions.groupby("House").agg(
    Hours=("Hour", "count"),
    Trigger_Rate=("Triggered", "mean"),
    Accepted_Rate=("Accepted", "mean"),
    Mean_Forecast_Error=("Forecast_Error", "mean"),
    Mean_RSC=("RSC", "mean"),
    Mean_Reschedules=("Reschedule_Count", "mean")
)

by_house["Trigger_Rate"] *= 100
by_house["Accepted_Rate"] *= 100

print(by_house.round(3))

print("\n3. FORECAST ERROR DISTRIBUTION")
print("==============================")

print(
    decisions["Forecast_Error"]
    .describe(
        percentiles=[0.25, 0.50, 0.75, 0.90, 0.95]
    )
    .round(4)
)

print("\n4. RSC DISTRIBUTION")
print("===================")

print(
    decisions["RSC"]
    .describe()
    .round(4)
)

print("\n5. DAILY SCHEDULE CHECK")
print("=======================")

print("Total schedule rows:", len(schedules))

print(
    "Unique house-day pairs:",
    schedules[["House", "Date"]]
    .drop_duplicates()
    .shape[0]
)

duplicates = schedules.duplicated(
    subset=["House", "Date", "Appliance"]
).sum()

print("Duplicate appliance schedules:", duplicates)

print("\n6. RESULTS SAVED")
print("================")

by_house.to_csv(
    "results/aeris_refit_house_summary.csv"
)

print(
    "results/aeris_refit_house_summary.csv"
)
