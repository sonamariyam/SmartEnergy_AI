
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load historical dataset
df = pd.read_csv("dataset/preprocessed_data.csv")

# Use training data to calculate thresholds
split_index = int(len(df) * 0.8)
train_data = df.iloc[:split_index].copy()

# Convert 15-minute consumption (kWh) into demand (kW)
train_data["Demand_kW"] = train_data["Usage_kWh"] * 4

# 2. Calculate demand thresholds
low_threshold = train_data["Demand_kW"].quantile(0.50)
high_threshold = train_data["Demand_kW"].quantile(0.90)

print("Low Demand Threshold:", round(low_threshold, 2), "kW")
print("High Demand Threshold:", round(high_threshold, 2), "kW")


# 3. Classify electricity demand
def classify_demand(demand):

    if demand < low_threshold:
        return "Low"

    elif demand < high_threshold:
        return "Medium"

    else:
        return "High"


# 4. Peak detection function
def detect_peak_load(forecast):

    forecast = forecast.copy()

    forecast["date"] = pd.to_datetime(forecast["date"])

    # Convert consumption into demand
    forecast["Demand_kW"] = (
        forecast["Predicted_Usage_kWh"] * 4
    )

    # Classify demand
    forecast["Demand_Level"] = (
        forecast["Demand_kW"].apply(classify_demand)
    )

    # Generate alerts
    forecast["Alert"] = np.where(
        forecast["Demand_Level"] == "High",
        "Peak Load Warning",
        "Normal"
    )

    return forecast


if __name__ == "__main__":

    # 5. Create output folder
    Path("peak_results").mkdir(exist_ok=True)

    periods = [
        "24hours",
        "7days",
        "30days"
    ]

    # 6. Analyze all forecast periods
    for period in periods:

        forecast = pd.read_csv(
            f"forecasts/forecast_{period}.csv"
        )

        result = detect_peak_load(forecast)

        # Identify maximum predicted demand
        peak = result.loc[
            result["Demand_kW"].idxmax()
        ]

        # Identify high demand periods
        high_demand = result[
            result["Demand_Level"] == "High"
        ]

        print(f"\nForecast Period: {period}")

        print("Maximum Predicted Demand:",
              round(peak["Demand_kW"], 2), "kW")

        print("Peak Date and Time:",
              peak["date"])

        print("High Demand Intervals:",
              len(high_demand))

        print("High Demand Duration:",
              len(high_demand) * 0.25, "hours")

        print("\nDemand Classification:")
        print(result["Demand_Level"].value_counts())

        # Save results
        result.to_csv(
            f"peak_results/peak_{period}.csv",
            index=False
        )

        # Save peak alerts separately
        high_demand.to_csv(
            f"peak_results/alerts_{period}.csv",
            index=False
        )

    # 7. Load 24-hour peak results
    result = pd.read_csv(
        "peak_results/peak_24hours.csv"
    )

    result["date"] = pd.to_datetime(result["date"])

    high_demand = result[
        result["Demand_Level"] == "High"
    ]

    # 8. Peak load visualization
    plt.figure(figsize=(14, 6))

    plt.plot(
        result["date"],
        result["Demand_kW"],
        color="blue",
        label="Predicted Demand"
    )

    plt.axhline(
        y=high_threshold,
        color="red",
        linestyle="--",
        label="High Demand Threshold"
    )

    plt.axhline(
        y=low_threshold,
        color="green",
        linestyle="--",
        label="Low Demand Threshold"
    )

    plt.scatter(
        high_demand["date"],
        high_demand["Demand_kW"],
        color="red",
        label="Peak Load",
        s=30
    )

    plt.title("Next 24 Hours Peak Load Prediction")
    plt.xlabel("Date and Time")
    plt.ylabel("Electricity Demand (kW)")
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    # 9. Demand classification chart
    counts = result["Demand_Level"].value_counts()

    counts = counts.reindex(
        ["Low", "Medium", "High"],
        fill_value=0
    )

    plt.figure(figsize=(8, 5))

    counts.plot(
        kind="bar",
        color=["green", "orange", "red"]
    )

    plt.title("Electricity Demand Classification")
    plt.xlabel("Demand Level")
    plt.ylabel("Number of 15-Minute Intervals")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()

    print("\nPeak Load Detection Completed Successfully!")
