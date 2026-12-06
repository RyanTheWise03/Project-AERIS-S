from pathlib import Path

DATA_PATH = Path("data/all_houses_merged.csv")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# Appliance columns in the merged CSV, based on the user's REFIT mapping.
SHIFTABLE_MAP = {
    "House1": {
        "Appliance4": "Washer dryer",
        "Appliance5": "Washing machine",
        "Appliance6": "Dishwasher",
    },
    "House2": {
        "Appliance2": "Washing machine",
        "Appliance3": "Dishwasher",
    },
    "House3": {
        "Appliance4": "Tumble dryer",
        "Appliance5": "Dishwasher",
        "Appliance6": "Washing machine",
    },
    "House4": {
        "Appliance4": "Washing machine 1",
        "Appliance5": "Washing machine 2",
    },
    "House5": {
        "Appliance2": "Tumble dryer",
        "Appliance3": "Washing machine",
        "Appliance4": "Dishwasher",
    },
    "House11": {
        "Appliance3": "Washing machine",
        "Appliance4": "Dishwasher",
    },
}

# Illustrative TOU tariff only; replace with a documented tariff for the study.
# Currency units per kWh.
TARIFF = [0.12]*7 + [0.20]*6 + [0.32]*5 + [0.20]*4 + [0.12]*2
MAX_POWER_W = 5000

# Synthetic operating assumptions, not REFIT-measured user constraints.
DEFAULT_EARLIEST = 8
DEFAULT_LATEST = 22
LAMBDA_ENTROPY = 0.7
EMA_ALPHA = 0.3
ERROR_THRESHOLD_W = 250.0
IMPROVEMENT_EPSILON = 0.02
