import numpy as np

def ema_forecast(train_values, alpha=0.3):
    """One-step recursive EMA fitted only on the supplied training sequence."""
    x = np.asarray(train_values, dtype=float)
    if len(x) < 2:
        raise ValueError("At least two observations are required.")
    level = x[0]
    forecasts = []
    for actual in x[1:]:
        forecasts.append(level)
        level = alpha * actual + (1-alpha) * level
    return np.asarray(forecasts)

def forecast_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    err = actual - predicted
    return {
        "MAE_W": float(np.mean(np.abs(err))),
        "RMSE_W": float(np.sqrt(np.mean(err**2))),
    }

def evaluate_ema(series, alpha=0.3, train_ratio=0.7):
    """Chronological split; no random shuffling."""
    x = np.asarray(series, dtype=float)
    split = int(len(x)*train_ratio)
    if split < 2 or len(x)-split < 1:
        raise ValueError("Not enough data for chronological train/test split.")
    # Initialize with training data, then forecast each test point using past actuals.
    level = x[0]
    for value in x[1:split]:
        level = alpha*value + (1-alpha)*level
    preds = []
    for actual in x[split:]:
        preds.append(level)
        level = alpha*actual + (1-alpha)*level
    return x[split:], np.asarray(preds), forecast_metrics(x[split:], preds)

import pandas as pd


def evaluate_ema_from_csv(
    csv_path,
    house_name,
    alpha=0.3,
    train_ratio=0.7
):
    """Evaluate EMA using cleaned hourly house data."""

    df = pd.read_csv(csv_path)

    df["Time"] = pd.to_datetime(df["Time"])

    # Select one house
    df = df[df["House"] == house_name].copy()

    # Sort chronologically
    df = df.sort_values("Time")

    # Remove invalid observations
    df = df.dropna(subset=["BaseLoad_W"])

    values = df["BaseLoad_W"].to_numpy(dtype=float)

    # Chronological evaluation
    actual, predicted, metrics = evaluate_ema(
        values,
        alpha=alpha,
        train_ratio=train_ratio
    )

    return actual, predicted, metrics