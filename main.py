import matplotlib.pyplot as plt
from config import RESULTS_DIR
from data_validation import load_data, validate
from appliance_profiles import extract_profiles
from prediction import evaluate_ema
from experiments import run_demo_experiment

def main():
    df = load_data()
    report, summary = validate(df)
    print("\\n=== Dataset summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")

    profiles = extract_profiles(df)
    print("\\n=== Initial appliance profiles ===")
    print(profiles.to_string(index=False))

    # Example household for the first forecasting smoke test.
    house = "House1"
    h = df[df["House"] == house].sort_values("Time").copy()
    h = h.dropna(subset=["BaseLoad_W"])
    # Avoid treating missing clock hours as consecutive observations.
    h = h.set_index("Time").resample("1h").mean(numeric_only=True)
    h["BaseLoad_W"] = h["BaseLoad_W"].interpolate(limit=2)
    series = h["BaseLoad_W"].dropna().to_numpy()
    actual, predicted, scores = evaluate_ema(series, alpha=0.3)
    print("\\n=== EMA chronological holdout: House1 BaseLoad ===")
    print(scores)

    plt.figure(figsize=(11,4))
    plt.plot(actual[:168], label="Actual")
    plt.plot(predicted[:168], label="EMA forecast")
    plt.title("House1 — first 168 test hours (EMA alpha=0.3)")
    plt.xlabel("Test hour")
    plt.ylabel("Base load (W)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR/"ema_house1_test.png", dpi=160)
    plt.close()

    # Scheduler smoke test uses a synthetic base-load day and synthetic appliance specs.
    # This is deliberately separate from REFIT results.
    daily_base = h["BaseLoad_W"].dropna().tail(24).to_numpy()
    if len(daily_base) == 24:
        try:
            schedule_df, metrics = run_demo_experiment(daily_base)
            print("\\n=== Synthetic scheduler smoke test (not research result) ===")
            print(schedule_df.to_string(index=False))
            print(metrics)
        except RuntimeError as exc:
            print("Scheduler found no feasible schedule:", exc)

    print(f"\\nOutputs saved in: {RESULTS_DIR.resolve()}")

if __name__ == "__main__":
    main()
