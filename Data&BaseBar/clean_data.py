import pandas as pd
from pathlib import Path

# File paths
input_path = Path("data/all_houses_merged.csv")
output_path = Path("data/all_houses_clean.csv")
report_path = Path("results/data_quality_report.csv")

# Create results folder if needed
report_path.parent.mkdir(parents=True, exist_ok=True)

# Load original data
df = pd.read_csv(input_path)

# Convert columns
df["Time"] = pd.to_datetime(df["Time"], errors="coerce")

numeric_columns = [
    "Aggregate",
    "Shiftable_Total_W"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Detect inconsistent rows
tolerance = 1.0  # Watts

df["Excess_W"] = (
    df["Shiftable_Total_W"] - df["Aggregate"]
)

df["Data_Quality_Flag"] = "OK"

invalid_mask = (
    df["Aggregate"].isna()
    | df["Shiftable_Total_W"].isna()
    | (df["Excess_W"] > tolerance)
)

df.loc[
    invalid_mask,
    "Data_Quality_Flag"
] = "INVALID_DATA"

# Recalculate BaseLoad
df["BaseLoad_W"] = (
    df["Aggregate"] - df["Shiftable_Total_W"]
)

# Do not use inconsistent rows for BaseLoad modeling
df.loc[invalid_mask, "BaseLoad_W"] = float("nan")

# Save cleaned dataset
df.to_csv(output_path, index=False)

# Create quality report
report = (
    df.groupby("House")
    .agg(
        Total_Rows=("Time", "count"),
        Invalid_Rows=(
            "Data_Quality_Flag",
            lambda x: (x != "OK").sum()
        )
    )
    .reset_index()
)

report.to_csv(report_path, index=False)

print("Data cleaning completed.")
print("Clean dataset:", output_path)
print("Quality report:", report_path)

print("\nTotal rows:", len(df))
print("Invalid rows:", invalid_mask.sum())

print("\nInvalid rows by house:")
print(
    df.loc[invalid_mask]
    .groupby("House")
    .size()
)

print("\nData quality report:")
print(report.to_string(index=False))