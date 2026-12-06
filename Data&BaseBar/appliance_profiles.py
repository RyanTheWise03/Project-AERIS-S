import pandas as pd
import numpy as np
from config import SHIFTABLE_MAP, RESULTS_DIR
from data_validation import load_data

def extract_profiles(df, active_threshold_w=10):
    """Estimate hourly active episodes; this is exploratory, not a true cycle detector."""
    output = []
    for house, g in df.groupby("House"):
        g = g.sort_values("Time").copy()
        mapping = SHIFTABLE_MAP.get(house, {})
        for col, name in mapping.items():
            if col not in g:
                continue
            x = g[["Time", col]].dropna().copy()
            x["active"] = x[col] > active_threshold_w
            # A new episode begins after an inactive hour or a timestamp gap > 1 hour.
            gap = x["Time"].diff().dt.total_seconds().div(3600)
            x["new_episode"] = x["active"] & (
                (~x["active"].shift(fill_value=False)) | (gap > 1.01)
            )
            x["episode_id"] = x["new_episode"].cumsum()
            active = x[x["active"]]
            if active.empty:
                output.append({
                    "House": house, "Column": col, "Appliance": name,
                    "Active_hours": 0, "Estimated_episodes": 0,
                    "Median_episode_hours": np.nan,
                    "Median_active_power_W": np.nan,
                    "P95_active_power_W": np.nan,
                    "Estimated_energy_per_episode_kWh": np.nan,
                })
                continue
            durations = active.groupby("episode_id").size()
            median_duration = float(durations.median())
            median_power = float(active[col].median())
            output.append({
                "House": house, "Column": col, "Appliance": name,
                "Active_hours": int(len(active)),
                "Estimated_episodes": int(active["episode_id"].nunique()),
                "Median_episode_hours": median_duration,
                "Median_active_power_W": median_power,
                "P95_active_power_W": float(active[col].quantile(.95)),
                "Estimated_energy_per_episode_kWh":
                    median_power * median_duration / 1000.0,
            })
    result = pd.DataFrame(output)
    result.to_csv(RESULTS_DIR / "appliance_profiles_initial.csv", index=False)
    return result

if __name__ == "__main__":
    df = load_data()
    profiles = extract_profiles(df)
    print(profiles.to_string(index=False))
