
import numpy as np
import pandas as pd

from scheduler import schedule, build_tariff


def validate_rolling_inputs(
    actual, forecast, current_hour, tariff, delta, window_h
):
    if not isinstance(current_hour, (int, np.integer)) or not 0 <= current_hour <= 23:
        raise ValueError("current_hour must be an integer from 0 to 23.")

    if not np.isfinite(delta) or delta < 0:
        raise ValueError("delta must be finite and nonnegative.")

    if not isinstance(window_h, (int, np.integer)) or window_h < 1:
        raise ValueError("window_h must be a positive integer.")

    if (
        actual.ndim != 1 or len(actual) != 24
        or forecast.ndim != 1 or len(forecast) != 24
    ):
        raise ValueError("Actual and forecast must each contain 24 values.")

    if not np.all(np.isfinite(forecast)) or np.any(forecast < 0):
        raise ValueError("Forecast must be finite and nonnegative.")

    if (
        tariff.ndim != 1 or len(tariff) != 24
        or not np.all(np.isfinite(tariff))
        or np.any(tariff < 0)
    ):
        raise ValueError("Tariff must contain 24 finite nonnegative values.")

    if np.any(actual[np.isfinite(actual)] < 0):
        raise ValueError("Actual load cannot be negative.")


def calculate_forecast_error(
    actual, forecast, current_hour, window_h=3
):
    """Relative MAE over completed hours before current_hour."""
    left = max(0, current_hour - window_h)

    obs = actual[left:current_hour]
    pred = forecast[left:current_hour]

    valid = np.isfinite(obs) & np.isfinite(pred)

    if not np.any(valid):
        return None

    mae = float(np.mean(np.abs(obs[valid] - pred[valid])))
    scale = max(float(np.mean(np.abs(obs[valid]))), 1.0)

    return mae / scale


def classify_appliances(appliances, previous_starts, current_hour):
    completed, running, future = [], [], []

    for app in appliances:
        start = previous_starts.get(app["name"])

        if start is None:
            future.append(app.copy())
            continue

        finish = int(start) + int(app["duration_h"])

        if finish <= current_hour:
            completed.append(app.copy())
        elif int(start) <= current_hour < finish:
            running.append(app.copy())
        else:
            future.append(app.copy())

    return completed, running, future


def add_running_load(
    base_load, running_appliances, previous_starts, current_hour
):
    load = np.asarray(base_load, dtype=float).copy()

    for app in running_appliances:
        finish = (
            int(previous_starts[app["name"]])
            + int(app["duration_h"])
        )

        remaining = max(0, finish - current_hour)

        for rel_hour in range(min(remaining, len(load))):
            load[rel_hour] += float(app["power_w"])

    return load


def add_future_scheduled_load(
    base_load, future_appliances, previous_starts, current_hour
):
    load = np.asarray(base_load, dtype=float).copy()

    for app in future_appliances:
        if app["name"] not in previous_starts:
            continue

        relative_start = (
            int(previous_starts[app["name"]]) - current_hour
        )

        for k in range(int(app["duration_h"])):
            t = relative_start + k

            if 0 <= t < len(load):
                load[t] += float(app["power_w"])

    return load


def _rows(appliances, starts, status):
    rows = []

    for app in appliances:
        start = starts.get(app["name"])

        rows.append({
            "Appliance": app["name"],
            "Start_hour": np.nan if start is None else int(start),
            "Duration_h": int(app["duration_h"]),
            "Power_W": float(app["power_w"]),
            "Status": status if start is not None else "unscheduled"
        })

    return rows


def _frame(*groups):
    rows = [row for group in groups for row in group]

    columns = [
        "Appliance", "Start_hour", "Duration_h",
        "Power_W", "Status"
    ]

    if not rows:
        return pd.DataFrame(columns=columns)

    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values("Appliance")
        .reset_index(drop=True)
    )


def _diagnostic_defaults():
    return {
        "accepted_new_schedule": False,
        "decision_reason": "No scheduling attempt.",
        "global_improvement": np.nan,
        "candidate_RSC": np.nan,
        "final_RSC": np.nan,
        "candidate_cost": np.nan,
        "previous_cost": np.nan,
        "candidate_PAR": np.nan,
        "previous_PAR": np.nan,
        "candidate_ramp_W": np.nan,
        "previous_ramp_W": np.nan,
        "candidate_preference_deviation_h": np.nan,
        "previous_preference_deviation_h": np.nan,
        "cost_improvement": np.nan,
        "PAR_improvement": np.nan,
        "preference_improvement": np.nan,
        "ramp_improvement": np.nan,
        "reschedule_count": 0,
        "stability_limit_exceeded": False,
        "completed_count": 0,
        "running_count": 0,
        "future_count": 0,
        "unschedulable_appliances": []
    }


def rolling_step(
    actual_base_load_w,
    forecast_base_load_w,
    appliances,
    current_hour,
    previous_starts=None,
    tariff=None,
    delta=0.10,
    window_h=3,
    improvement_epsilon=0.02,
    max_rsc=0.25,
    max_power_w=None
):
    actual = np.asarray(actual_base_load_w, dtype=float)
    forecast = np.asarray(forecast_base_load_w, dtype=float)

    tariff = (
        build_tariff()
        if tariff is None
        else np.asarray(tariff, dtype=float)
    )

    validate_rolling_inputs(
        actual, forecast, current_hour,
        tariff, delta, window_h
    )

    previous = (
        {}
        if previous_starts is None
        else dict(previous_starts)
    )

    names = {app["name"] for app in appliances}
    unknown = set(previous) - names

    if unknown:
        raise ValueError(
            f"Unknown names in previous_starts: {sorted(unknown)}"
        )

    for name, start in previous.items():
        if (
            not isinstance(start, (int, np.integer))
            or not 0 <= start <= 23
        ):
            raise ValueError(
                f"Previous start for {name} must be an integer from 0 to 23."
            )

    error = calculate_forecast_error(
        actual, forecast, current_hour, window_h
    )

    triggered = error is not None and error > delta

    horizon = 24 - current_hour

    remaining_forecast = forecast[current_hour:].copy()
    remaining_tariff = tariff[current_hour:].copy()

    completed, running, future = classify_appliances(
        appliances, previous, current_hour
    )

    base = add_running_load(
        remaining_forecast, running, previous, current_hour
    )

    completed_rows = _rows(completed, previous, "completed")
    running_rows = _rows(running, previous, "running")

    details = _diagnostic_defaults()
    details.update({
        "forecast_error": error,
        "completed_count": len(completed),
        "running_count": len(running),
        "future_count": len(future)
    })

    if not triggered:
        load = add_future_scheduled_load(
            base, future, previous, current_hour
        )

        future_rows = _rows(future, previous, "scheduled")

        details["decision_reason"] = (
            "Forecast error did not exceed delta."
        )

        return {
            "triggered": False,
            "forecast_error": error,
            "schedule": _frame(
                completed_rows, running_rows, future_rows
            ),
            "load": load,
            "details": details
        }

    if not future:
        details["decision_reason"] = (
            "No remaining schedulable appliances."
        )

        return {
            "triggered": True,
            "forecast_error": error,
            "schedule": _frame(completed_rows, running_rows),
            "load": base,
            "details": details
        }

    adjusted = []
    unschedulable = []
    relative_previous = {}

    for app in future:
        item = app.copy()

        duration = int(item["duration_h"])

        item["earliest"] = max(
            0, int(app["earliest"]) - current_hour
        )

        # latest is an absolute completion deadline.
        item["latest"] = min(
            horizon, int(app["latest"]) - current_hour
        )

        last_start = item["latest"] - duration

        if item["earliest"] > last_start:
            unschedulable.append(app["name"])
            continue

        item["preferred_start"] = min(
            max(
                item["earliest"],
                int(app["preferred_start"]) - current_hour
            ),
            last_start
        )

        adjusted.append(item)

        if app["name"] in previous:
            relative_previous[app["name"]] = (
                int(previous[app["name"]]) - current_hour
            )

    details["unschedulable_appliances"] = unschedulable
    details["future_count"] = len(adjusted)

    if not adjusted:
        missed_rows = [{
            "Appliance": app["name"],
            "Start_hour": np.nan,
            "Duration_h": int(app["duration_h"]),
            "Power_W": float(app["power_w"]),
            "Status": "missed_deadline"
        } for app in future]

        details["decision_reason"] = (
            "No future appliance has a feasible remaining time window."
        )

        return {
            "triggered": True,
            "forecast_error": error,
            "schedule": _frame(
                completed_rows, running_rows, missed_rows
            ),
            "load": base,
            "details": details
        }

    result, new_load, schedule_details = schedule(
        base_load_w=base,
        appliances=adjusted,
        tariff=remaining_tariff,
        max_power_w=max_power_w,
        previous_starts=relative_previous or None,
        improvement_epsilon=improvement_epsilon,
        max_rsc=max_rsc
    )

    # Copy all diagnostic values from scheduler.py.
    details.update(schedule_details)

    # Convert valid relative starts to absolute daily hours.
    result = result.copy()

    result["Start_hour"] = pd.to_numeric(
        result["Start_hour"], errors="coerce"
    )

    valid = result["Start_hour"].notna()

    result.loc[valid, "Start_hour"] = (
        result.loc[valid, "Start_hour"] + current_hour
    )

    result["Status"] = "scheduled"

    missed_rows = [{
        "Appliance": app["name"],
        "Start_hour": np.nan,
        "Duration_h": int(app["duration_h"]),
        "Power_W": float(app["power_w"]),
        "Status": "missed_deadline"
    } for app in future if app["name"] in unschedulable]

    return {
        "triggered": True,
        "forecast_error": error,
        "schedule": _frame(
            result.to_dict("records"),
            completed_rows,
            running_rows,
            missed_rows
        ),
        "load": new_load,
        "details": details
    }
