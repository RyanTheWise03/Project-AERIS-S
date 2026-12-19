import pandas as pd

df = pd.read_csv("data/hourly_House3.csv")
df["Time"] = pd.to_datetime(df["Time"])

target = pd.Timestamp("2014-04-06 09:00:00")

nearby = df[
    (df["Time"] >= target - pd.Timedelta(days=1)) &
    (df["Time"] <= target + pd.Timedelta(days=1))
]

cols = [
    "Time",
    "Aggregate",
    "Appliance2",
    "Appliance4",
    "Appliance5",
    "Appliance6",
    "Shiftable_Total_W",
    "BaseLoad_W"
]

print(nearby[cols].to_string(index=False))