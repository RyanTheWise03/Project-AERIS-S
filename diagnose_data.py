import pandas as pd

df = pd.read_csv("data/hourly_House3.csv")

df["Time"] = pd.to_datetime(df["Time"])

df["Excess_W"] = (
    df["Shiftable_Total_W"] - df["Aggregate"]
)

problem_rows = df[df["Excess_W"] > 1]

print("Number of problematic rows:", len(problem_rows))

print("\nProblematic rows:")

print(
    problem_rows[
        [
            "Time",
            "Aggregate",
            "Shiftable_Total_W",
            "Excess_W",
            "Appliance2",
            "Appliance4",
            "Appliance5",
            "Appliance6"
        ]
    ].to_string(index=False)
)