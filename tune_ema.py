import pandas as pd
import numpy as np

df = pd.read_csv("data/all_houses_clean.csv")
df["Time"] = pd.to_datetime(df["Time"])

houses = ["House1", "House2", "House3",
          "House4", "House5", "House11"]

alphas = [0.1, 0.2, 0.3, 0.4, 0.5,
          0.6, 0.7, 0.8, 0.9]


def ema_predict(train, test, alpha):
    level = train[0]

    for value in train[1:]:
        level = alpha * value + (1 - alpha) * level

    predictions = []

    for actual in test:
        predictions.append(level)
        level = alpha * actual + (1 - alpha) * level

    return np.array(predictions)


validation_results = {}

for house in houses:
    data = df[df["House"] == house].copy()
    data = data.sort_values("Time")
    data = data.dropna(subset=["BaseLoad_W"])

    values = data["BaseLoad_W"].to_numpy(dtype=float)

    n = len(values)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)

    train = values[:train_end]
    validation = values[train_end:val_end]

    for alpha in alphas:
        predicted = ema_predict(train, validation, alpha)

        mae = np.mean(np.abs(validation - predicted))

        validation_results.setdefault(alpha, []).append(mae)


print("\nVALIDATION RESULTS")
print("------------------")

for alpha in alphas:
    avg_mae = np.mean(validation_results[alpha])
    print(f"Alpha={alpha} | Average MAE={avg_mae:.2f} W")


best_alpha = min(
    alphas,
    key=lambda a: np.mean(validation_results[a])
)

print("\nSelected Alpha:", best_alpha)


print("\nFINAL TEST RESULTS")
print("------------------")

for house in houses:
    data = df[df["House"] == house].copy()
    data = data.sort_values("Time")
    data = data.dropna(subset=["BaseLoad_W"])

    values = data["BaseLoad_W"].to_numpy(dtype=float)

    n = len(values)
    train_end = int(n * 0.6)
    val_end = int(n * 0.8)

    train_and_validation = values[:val_end]
    test = values[val_end:]

    predicted = ema_predict(
        train_and_validation,
        test,
        best_alpha
    )

    mae = np.mean(np.abs(test - predicted))
    rmse = np.sqrt(np.mean((test - predicted) ** 2))

    print(
        f"{house} | MAE={mae:.2f} W | "
        f"RMSE={rmse:.2f} W"
    )