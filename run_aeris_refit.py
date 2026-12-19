
import os
import json
import numpy as np
import pandas as pd

from scheduler import schedule, build_tariff
from rolling_scheduler import rolling_step


# ============================================================
# 1. Project settings
# ============================================================

DATA_PATH = os.path.join(
    "data",
    "all_houses_clean.csv"
)

RESULTS_DIR = "results"

ALPHA = 0.9
DELTA = 0.10
WINDOW_H = 3
IMPROVEMENT_EPSILON = 0.02
MAX_RSC = 0.25

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 2. Approximate appliance profiles
# ============================================================

APPLIANCE_CONFIG = {

    "House1": [
        {
            "name": "Washer Dryer",
            "earliest": 7,
            "latest": 23,
            "duration_h": 1,
            "power_w": 398,
            "preferred_start": 19,
            "preference_weight": 1.0
        },
        {
            "name": "Washing Machine",
            "earliest": 7,
            "latest": 23,
            "duration_h": 2,
            "power_w": 437,
            "preferred_start": 18,
            "preference_weight": 1.0
        },
        {
            "name": "Dishwasher",
            "earliest": 7,
            "latest": 23,
            "duration_h": 1,
            "power_w": 979,
            "preferred_start": 20,
            "preference_weight": 1.2
        }
    ],

    "House2": [
        {
            "name": "Washing Machine",
            "earliest": 7,
            "latest": 23,
            "duration_h": 3,
            "power_w": 645,
            "preferred_start": 18,
            "preference_weight": 1.0
        },
        {
            "name": "Dishwasher",
            "earliest": 7,
            "latest": 23,
            "duration_h": 3,
            "power_w": 946,
            "preferred_start": 20,
            "preference_weight": 1.2
        }
    ],

    "House3": [
        {
            "name": "Tumble Dryer",
            "earliest": 7,
            "latest": 23,
            "duration_h": 2,
            "power_w": 1401,
            "preferred_start": 19,
            "preference_weight": 1.0
        },
        {
            "name": "Dishwasher",
            "earliest": 7,
            "latest": 23,
            "duration_h": 2,
            "power_w": 1117,
            "preferred_start": 20,
            "preference_weight": 1.2
        },
        {
            "name": "Washing Machine",
            "earliest": 7,
            "latest": 23,
            "duration_h": 2,
            "power_w": 662,
            "preferred_start": 18,
            "preference_weight": 1.0
        }
    ],

    "House4": [
        {
            "name": "Washing Machine 1",
            "earliest": 7,
            "latest": 23,
            "duration_h": 2,
            "power_w": 1031,
            "preferred_start": 18,
            "preference_weight": 1.0
        },
        {
            "name": "Washing Machine 2",
            "earliest": 7,
            "latest": 23,
            "duration_h": 2,
            "power_w": 737,
            "preferred_start": 20,
            "preference_weight": 1.0
        }
    ],

    "House5": [
        {
            "name": "Tumble Dryer",
            "earliest": 7,
            "latest": 23,
            "duration_h": 3,
            "power_w": 1300,
            "preferred_start": 19,
            "preference_weight": 1.0
        },
        {
            "name": "Washing Machine",
            "earliest": 7,
            "latest": 23,
            "duration_h": 2,
            "power_w": 495,
            "preferred_start": 18,
            "preference_weight": 1.0
        },
        {
            "name": "Dishwasher",
            "earliest": 7,
            "latest": 23,
            "duration_h": 2,
            "power_w": 581,
            "preferred_start": 20,
            "preference_weight": 1.2
        }
    ],

    "House11": [
        {
            "name": "Washing Machine",
            "earliest": 7,
            "latest": 23,
            "duration_h": 2,
            "power_w": 466,
            "preferred_start": 18,
            "preference_weight": 1.0
        },
        {
            "name": "Dishwasher",
            "earliest": 7,
            "latest": 23,
            "duration_h": 2,
            "power_w": 684,
            "preferred_start": 20,
            "preference_weight": 1.2
        }
    ]
}


# ============================================================
# 3. EMA helper functions
# ============================================================

def update_ema(level, actual, alpha):

    return (
        alpha * actual
        + (1 - alpha) * level
    )


def initial_ema_level(history, alpha):

    values = np.asarray(
        history,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return None

    level = float(values[0])

    for value in values[1:]:

        level = update_ema(
            level,
            float(value),
            alpha
        )

    return level


# ============================================================
# 4. Find complete 24-hour days
# ============================================================

def get_complete_days(house_df):

    house_df = house_df.copy()

    house_df["Time"] = pd.to_datetime(
        house_df["Time"]
    )

    house_df = house_df.sort_values(
        "Time"
    )

    house_df = house_df.dropna(
        subset=["BaseLoad_W"]
    )

    house_df["Day"] = (
        house_df["Time"].dt.date
    )

    complete_days = []

    for day, group in house_df.groupby("Day"):

        group = group.sort_values("Time")

        if len(group) != 24:
            continue

        times = group["Time"].reset_index(
            drop=True
        )

        expected = pd.date_range(
            start=times.iloc[0],
            periods=24,
            freq="h"
        )

        if not times.equals(
            pd.Series(expected)
        ):
            continue

        if times.iloc[0].hour != 0:
            continue

        values = group[
            "BaseLoad_W"
        ].to_numpy(dtype=float)

        if not np.all(np.isfinite(values)):
            continue

        if np.any(values < 0):
            continue

        complete_days.append(
            (day, group)
        )

    return complete_days


# ============================================================
# 5. Safe conversion of schedule starts
# ============================================================

def extract_valid_starts(schedule_df):

    if schedule_df is None or schedule_df.empty:
        return {}

    if not {
        "Appliance",
        "Start_hour"
    }.issubset(schedule_df.columns):
        return {}

    temp = schedule_df.copy()

    temp["Start_hour"] = pd.to_numeric(
        temp["Start_hour"],
        errors="coerce"
    )

    temp = temp[
        temp["Start_hour"].notna()
    ]

    temp = temp[
        np.isfinite(temp["Start_hour"])
    ]

    return {
        str(row["Appliance"]): int(row["Start_hour"])
        for _, row in temp.iterrows()
    }


# ============================================================
# 6. Run one house
# ============================================================

def run_one_house(
    house_name,
    house_df,
    appliances,
    tariff
):

    house_df = house_df.copy()

    house_df["Time"] = pd.to_datetime(
        house_df["Time"]
    )

    house_df = house_df.sort_values(
        "Time"
    ).reset_index(drop=True)

    complete_days = get_complete_days(
        house_df
    )

    decision_rows = []
    schedule_rows = []

    all_values = house_df[
        "BaseLoad_W"
    ].to_numpy(dtype=float)

    all_times = pd.to_datetime(
        house_df["Time"]
    ).to_numpy()

    # --------------------------------------------------------
    # Process each complete day
    # --------------------------------------------------------

    for day, day_df in complete_days:

        day_df = day_df.sort_values(
            "Time"
        )

        actual = day_df[
            "BaseLoad_W"
        ].to_numpy(dtype=float)

        day_start = pd.Timestamp(
            day_df["Time"].iloc[0]
        )

        history_mask = (
            pd.to_datetime(all_times)
            < day_start
        )

        history = all_values[
            history_mask
        ]

        level = initial_ema_level(
            history,
            ALPHA
        )

        # Avoid target leakage.
        # Days without historical observations are excluded.

        if level is None:
            continue

        returned_schedule = pd.DataFrame()

        # ----------------------------------------------------
        # Initial day-ahead forecast
        # ----------------------------------------------------

        initial_forecast = np.full(
            24,
            level,
            dtype=float
        )

        initial_result, initial_load, initial_details = schedule(

            base_load_w=initial_forecast,

            appliances=appliances,

            tariff=tariff,

            previous_starts=None,

            improvement_epsilon=IMPROVEMENT_EPSILON,

            max_rsc=MAX_RSC
        )

        # NaN-safe initial schedule extraction.

        previous_starts = extract_valid_starts(
            initial_result
        )

        # ----------------------------------------------------
        # Hourly rolling operation
        # ----------------------------------------------------

        hourly_forecasts = np.zeros(
            24,
            dtype=float
        )

        for hour in range(24):

            # Forecast before observing current actual value.

            hourly_forecasts[hour] = level

            forecast_profile = np.full(
                24,
                level,
                dtype=float
            )

            # Preserve past one-step-ahead predictions.

            forecast_profile[:hour] = (
                hourly_forecasts[:hour]
            )

            result = rolling_step(

                actual_base_load_w=actual,

                forecast_base_load_w=forecast_profile,

                appliances=appliances,

                current_hour=hour,

                previous_starts=previous_starts,

                tariff=tariff,

                delta=DELTA,

                window_h=WINDOW_H,

                improvement_epsilon=IMPROVEMENT_EPSILON,

                max_rsc=MAX_RSC
            )

            returned_schedule = result["schedule"]

            # Update previous starts safely.
            # NaN starts are not included.

            valid_starts = extract_valid_starts(
                returned_schedule
            )

            previous_starts = valid_starts

            details = result["details"]

            # ------------------------------------------------
            # Diagnostic information
            # ------------------------------------------------

            improvements = details.get(
                "improvement_by_criterion",
                {}
            )

            if not isinstance(improvements, dict):
                improvements = {}

            improvements_json = json.dumps(
                improvements,
                ensure_ascii=False,
                default=str
            )

            unschedulable = details.get(
                "unschedulable_appliances",
                []
            )

            unschedulable_json = json.dumps(
                unschedulable,
                ensure_ascii=False
            )

            # ------------------------------------------------
            # Save hourly decision
            # ------------------------------------------------

            decision_rows.append({

                # Identification

                "House": house_name,

                "Date": str(day),

                "Hour": hour,

                # Forecast information

                "Forecast_W": hourly_forecasts[hour],

                "Actual_W": actual[hour],

                "Forecast_Error": result["forecast_error"],

                # Scheduling decision

                "Triggered": result["triggered"],

                "Accepted": details.get(
                    "accepted_new_schedule",
                    False
                ),

                "Decision_Reason": details.get(
                    "decision_reason",
                    "Not provided"
                ),

                "Global_Improvement": details.get(
                    "global_improvement",
                    np.nan
                ),

                # Stability diagnostics

                "RSC": details.get(
                    "final_RSC",
                    details.get("RSC", np.nan)
                ),

                "Candidate_RSC": details.get(
                    "candidate_RSC",
                    np.nan
                ),

                "Final_RSC": details.get(
                    "final_RSC",
                    np.nan
                ),

                "Stability_Limit_Exceeded": details.get(
                    "stability_limit_exceeded",
                    False
                ),

                # Candidate schedule metrics

                "Candidate_Cost": details.get(
                    "candidate_cost",
                    np.nan
                ),

                "Candidate_PAR": details.get(
                    "candidate_PAR",
                    np.nan
                ),

                "Candidate_Ramp_W": details.get(
                    "candidate_ramp_W",
                    np.nan
                ),

                "Candidate_Preference_Deviation_h": details.get(
                    "candidate_preference_deviation_h",
                    np.nan
                ),

                # Previous schedule metrics

                "Previous_Cost": details.get(
                    "previous_cost",
                    np.nan
                ),

                "Previous_PAR": details.get(
                    "previous_PAR",
                    np.nan
                ),

                "Previous_Ramp_W": details.get(
                    "previous_ramp_W",
                    np.nan
                ),

                "Previous_Preference_Deviation_h": details.get(
                    "previous_preference_deviation_h",
                    np.nan
                ),

                # Criterion-level improvements

                "Improvement_By_Criterion": improvements_json,

                # Rolling scheduler information

                "Reschedule_Count": details.get(
                    "reschedule_count",
                    0
                ),

                "Completed_Count": details.get(
                    "completed_count",
                    0
                ),

                "Running_Count": details.get(
                    "running_count",
                    0
                ),

                "Future_Count": details.get(
                    "future_count",
                    0
                ),

                "Unschedulable_Appliances": unschedulable_json
            })

            # ------------------------------------------------
            # Update EMA after observing actual value
            # ------------------------------------------------

            level = update_ema(
                level,
                actual[hour],
                ALPHA
            )

        # ----------------------------------------------------
        # Save final daily appliance schedules
        # ----------------------------------------------------

        final_status = {}

        if (
            not returned_schedule.empty
            and "Status" in returned_schedule.columns
        ):

            final_status = dict(
                zip(
                    returned_schedule["Appliance"],
                    returned_schedule["Status"]
                )
            )

        for app in appliances:

            appliance_name = app["name"]

            start_hour = previous_starts.get(
                appliance_name
            )

            schedule_rows.append({

                "House": house_name,

                "Date": str(day),

                "Appliance": appliance_name,

                "Start_hour": (
                    int(start_hour)
                    if start_hour is not None
                    else np.nan
                ),

                "Status": final_status.get(
                    appliance_name,
                    (
                        "scheduled"
                        if start_hour is not None
                        else "unscheduled"
                    )
                )
            })

    return decision_rows, schedule_rows


# ============================================================
# 7. Main experiment
# ============================================================

def main():

    print("\nAERIS-S REFIT EXPERIMENT")

    print("========================")

    if not os.path.exists(DATA_PATH):

        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH
    )

    required_columns = [
        "Time",
        "House",
        "BaseLoad_W"
    ]

    missing = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["Time"] = pd.to_datetime(
        df["Time"],
        errors="coerce"
    )

    df["BaseLoad_W"] = pd.to_numeric(
        df["BaseLoad_W"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "Time",
            "House",
            "BaseLoad_W"
        ]
    )

    tariff = build_tariff()

    all_decisions = []

    all_schedules = []

    # --------------------------------------------------------
    # Run all houses
    # --------------------------------------------------------

    for house_name, appliances in APPLIANCE_CONFIG.items():

        house_df = df[
            df["House"].astype(str) == house_name
        ].copy()

        if house_df.empty:

            print(
                f"\n{house_name}: no data found. Skipped."
            )

            continue

        print(
            f"\nRunning {house_name}..."
        )

        decisions, schedules = run_one_house(

            house_name,

            house_df,

            appliances,

            tariff
        )

        all_decisions.extend(
            decisions
        )

        all_schedules.extend(
            schedules
        )

        evaluated_days = len(
            set(
                row["Date"]
                for row in schedules
            )
        )

        print(
            f"  Evaluated days: {evaluated_days}"
        )

        print(
            f"  Hourly decisions: {len(decisions)}"
        )

    # --------------------------------------------------------
    # Create output DataFrames
    # --------------------------------------------------------

    decisions_df = pd.DataFrame(
        all_decisions
    )

    schedules_df = pd.DataFrame(
        all_schedules
    )

    # --------------------------------------------------------
    # Save output CSV files
    # --------------------------------------------------------

    decisions_path = os.path.join(
        RESULTS_DIR,
        "aeris_refit_hourly_decisions.csv"
    )

    schedules_path = os.path.join(
        RESULTS_DIR,
        "aeris_refit_daily_schedules.csv"
    )

    decisions_df.to_csv(
        decisions_path,
        index=False
    )

    schedules_df.to_csv(
        schedules_path,
        index=False
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\nEXPERIMENT FINISHED")

    print("===================")

    print(
        "Hourly decisions:",
        len(decisions_df)
    )

    print(
        "Daily schedules:",
        len(schedules_df)
    )

    if not decisions_df.empty:

        print(
            "\nTrigger rate:",
            round(
                decisions_df["Triggered"].mean() * 100,
                2
            ),
            "%"
        )

        print(
            "Accepted schedule rate:",
            round(
                decisions_df["Accepted"].mean() * 100,
                2
            ),
            "%"
        )

        triggered_df = decisions_df[
            decisions_df["Triggered"] == True
        ]

        if not triggered_df.empty:

            print(
                "Accepted among triggered:",
                round(
                    triggered_df["Accepted"].mean() * 100,
                    2
                ),
                "%"
            )

    print(
        "\nSaved files:"
    )

    print(
        decisions_path
    )

    print(
        schedules_path
    )


# ============================================================
# 8. Entry point
# ============================================================

if __name__ == "__main__":

    main()
