import numpy as np
import pandas as pd
from config import RESULTS_DIR, MAX_POWER_W
from scheduler import schedule, build_tariff

def run_demo_experiment(base_load_w):
    """Transparent synthetic scenario to smoke-test the scheduler."""
    appliances = [
        {"name":"Washing machine","power_w":700,"duration_h":2,
         "earliest":8,"latest":22,"preferred_start":18,"preference_weight":1.0},
        {"name":"Dishwasher","power_w":1200,"duration_h":2,
         "earliest":9,"latest":23,"preferred_start":20,"preference_weight":1.0},
        {"name":"Tumble dryer","power_w":1800,"duration_h":1,
         "earliest":10,"latest":23,"preferred_start":21,"preference_weight":1.0},
    ]
    # Clearly labeled synthetic test tariff and appliance assumptions.
    schedule_df, load, result = schedule(
        base_load_w, appliances, tariff=build_tariff(),
        max_power_w=MAX_POWER_W
    )
    schedule_df.to_csv(RESULTS_DIR/"demo_schedule.csv", index=False)
    pd.DataFrame([result]).to_csv(RESULTS_DIR/"demo_metrics.csv", index=False)
    return schedule_df, result
