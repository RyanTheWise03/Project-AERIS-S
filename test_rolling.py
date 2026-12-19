
import numpy as np

from rolling_scheduler import rolling_step


appliances = [
    {
        "name": "Washing Machine",
        "earliest": 8,
        "latest": 20,
        "duration_h": 2,
        "power_w": 500,
        "preferred_start": 10,
        "preference_weight": 1.0
    },
    {
        "name": "Dishwasher",
        "earliest": 12,
        "latest": 23,
        "duration_h": 2,
        "power_w": 700,
        "preferred_start": 18,
        "preference_weight": 1.0
    },
    {
        "name": "Tumble Dryer",
        "earliest": 14,
        "latest": 24,
        "duration_h": 2,
        "power_w": 1200,
        "preferred_start": 21,
        "preference_weight": 1.0
    }
]

# Forecast for 24 hours.
forecast = np.full(24, 400.0)

# Actual measurements available up to hour 7.
actual = np.full(24, np.nan)
actual[:8] = 400.0
actual[7] = 600.0

previous_starts = {
    "Washing Machine": 18,
    "Dishwasher": 20,
    "Tumble Dryer": 22
}

result = rolling_step(
    actual_base_load_w=actual,
    forecast_base_load_w=forecast,
    appliances=appliances,
    current_hour=7,
    previous_starts=previous_starts,
    delta=0.10,
    window_h=3,
    improvement_epsilon=0.02,
    max_rsc=0.25
)

print("\nROLLING SCHEDULER TEST")
print("----------------------")

print("Triggered:", result["triggered"])
print("Forecast error:", result["forecast_error"])

print("\nSchedule:")
print(result["schedule"])

print("\nDetails:")
print(result["details"])
