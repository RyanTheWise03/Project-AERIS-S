from prediction import evaluate_ema_from_csv

houses = [
    "House1",
    "House2",
    "House3",
    "House4",
    "House5",
    "House11"
]

alphas = [0.3, 0.6, 0.7]

for house in houses:
    print(f"\n===== {house} =====")

    for alpha in alphas:
        actual, predicted, metrics = evaluate_ema_from_csv(
            csv_path="data/all_houses_clean.csv",
            house_name=house,
            alpha=alpha,
            train_ratio=0.7
        )

        print(
            f"Alpha={alpha} | "
            f"MAE={metrics['MAE_W']:.2f} W | "
            f"RMSE={metrics['RMSE_W']:.2f} W"
        )