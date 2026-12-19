import pandas as pd
import numpy as np
from config import DATA_PATH, SHIFTABLE_MAP, RESULTS_DIR

REQUIRED = {"House", "Time", "Aggregate", "BaseLoad_W", "Shiftable_Total_W"}

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df["Time"] = pd.to_datetime(df["Time"], errors="coerce")
    df = df.dropna(subset=["Time"]).copy()
    numeric = [c for c in df.columns if c.startswith("Appliance") or c in
               ["Aggregate", "BaseLoad_W", "Shiftable_Total_W"]]
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values(["House", "Time"])
    return df

def validate(df):
    rows = []
    for house, group in df.groupby("House"):
        mapping = SHIFTABLE_MAP.get(house, {})
        for col, name in mapping.items():
            if col not in group:
                continue
            s = group[col]
            active = s[s > 10]
            rows.append({
                "House": house,
                "Column": col,
                "Appliance": name,
                "Rows": len(group),
                "Missing_pct": round(s.isna().mean()*100, 3),
                "Active_hours": int((s > 10).sum()),
                "Active_pct": round((s > 10).mean()*100, 3),
                "Mean_active_W": round(active.mean(), 2) if len(active) else np.nan,
                "P95_active_W": round(active.quantile(.95), 2) if len(active) else np.nan,
                "Max_W": round(s.max(), 2) if s.notna().any() else np.nan,
            })
    report = pd.DataFrame(rows)
    if not report.empty:
        report.to_csv(RESULTS_DIR / "data_quality_report.csv", index=False)
    # Check consistency between total household and components.
    check = df[["Aggregate", "Shiftable_Total_W", "BaseLoad_W"]].dropna()
    check["reconstruction_error_W"] = (
        check["Aggregate"] - check["Shiftable_Total_W"] - check["BaseLoad_W"]
    )
    summary = {
        "n_rows": int(len(df)),
        "n_houses": int(df["House"].nunique()),
        "time_min": str(df["Time"].min()),
        "time_max": str(df["Time"].max()),
        "negative_aggregate_rows": int((df["Aggregate"] < 0).sum()),
        "negative_baseload_rows": int((df["BaseLoad_W"] < 0).sum()),
        "reconstruction_abs_error_mean_W": float(check["reconstruction_error_W"].abs().mean()),
        "reconstruction_abs_error_max_W": float(check["reconstruction_error_W"].abs().max()),
    }
    pd.Series(summary).to_csv(RESULTS_DIR / "dataset_summary.csv", header=["value"])
    return report, summary

if __name__ == "__main__":
    data = load_data()
    report, summary = validate(data)
    print("DATASET SUMMARY")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print("\\nDEVICE QUALITY REPORT")
    print(report.to_string(index=False))
