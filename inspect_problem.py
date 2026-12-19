import pandas as pd

df = pd.read_csv("data/all_houses_merged.csv")

row = df[
    (df["House"] == "House3") &
    (df["Time"] == "2014-04-06 09:00:00")
]

if row.empty:
    print("Row not found!")
else:
    appliance_cols = [
        c for c in df.columns
        if c.startswith("Appliance")
    ]

    print("\n=== Problem row details ===")

    print(row[
        ["House", "Time", "Aggregate",
         "Shiftable_Total_W", "BaseLoad_W"]
    ].to_string(index=False))

    print("\n=== Individual appliance values ===")

    print(row[appliance_cols].to_string(index=False))

    print("\n=== Sum of all appliances ===")

    print(row[appliance_cols].sum(axis=1).iloc[0])