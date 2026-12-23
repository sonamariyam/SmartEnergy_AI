
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# 1. Load peak load prediction results
df = pd.read_csv("peak_results/peak_24hours.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# 2. Electricity tariff settings
# Example tariff values (Rs/kWh)
LOW_TARIFF = 6
MEDIUM_TARIFF = 8
HIGH_TARIFF = 10

# Example machinery specifications
MACHINE_POWER = 50       # kW
OPERATING_HOURS = 4     # Hours

# 3. Generate recommendations
def recommend_operation(level):

    if level == "Low":
        return "Recommended for heavy machinery"

    elif level == "Medium":
        return "Continue normal operations"

    else:
        return "Avoid additional heavy machinery"


df["Recommendation"] = df["Demand_Level"].apply(
    recommend_operation
)

# 4. Assign illustrative electricity tariffs
tariff_mapping = {
    "Low": LOW_TARIFF,
    "Medium": MEDIUM_TARIFF,
    "High": HIGH_TARIFF
}

df["Tariff"] = df["Demand_Level"].map(
    tariff_mapping
)

# 5. Calculate estimated electricity cost
df["Estimated_Cost"] = (
    df["Predicted_Usage_kWh"] * df["Tariff"]
)

# 6. Identify low-demand periods
low_demand = df[
    df["Demand_Level"] == "Low"
].copy()

# 7. Identify high-demand periods
high_demand = df[
    df["Demand_Level"] == "High"
].copy()

# 8. Calculate machinery energy requirement
machine_energy = MACHINE_POWER * OPERATING_HOURS

# 9. Estimate operating cost
peak_cost = machine_energy * HIGH_TARIFF
off_peak_cost = machine_energy * LOW_TARIFF

potential_savings = peak_cost - off_peak_cost

savings_percentage = (
    potential_savings / peak_cost
) * 100

# 10. Find suitable continuous operating window
def find_best_operating_window(data, hours, power):

    intervals = int(hours * 4)

    if intervals <= 0 or intervals > len(data):
        return None

    best_window = None
    lowest_demand = float("inf")

    for i in range(len(data) - intervals + 1):

        window = data.iloc[i:i + intervals]

        # Consider only continuous low-demand windows
        if not (window["Demand_Level"] == "Low").all():
            continue

        # Ensure timestamps are consecutive
        gaps = window["date"].diff().dropna()

        if not (gaps == pd.Timedelta(minutes=15)).all():
            continue

        average_demand = window["Demand_kW"].mean()

        if average_demand < lowest_demand:

            lowest_demand = average_demand

            best_window = {
                "Start_Time": window["date"].iloc[0],
                "End_Time": (
                    window["date"].iloc[-1]
                    + pd.Timedelta(minutes=15)
                ),
                "Average_Demand_kW": average_demand,
                "Combined_Peak_kW": (
                    window["Demand_kW"].max() + power
                ),
                "Estimated_Cost": (
                    power * 0.25 * window["Tariff"].sum()
                )
            }

    return best_window


best_window = find_best_operating_window(
    df,
    OPERATING_HOURS,
    MACHINE_POWER
)

# 11. Display optimization results
print("\nENERGY OPTIMIZATION REPORT")

print("\nTotal Predicted Consumption:",
      round(df["Predicted_Usage_kWh"].sum(), 2),
      "kWh")

print("Estimated Electricity Cost:",
      round(df["Estimated_Cost"].sum(), 2),
      "Rs")

print("\nLow Demand Duration:",
      len(low_demand) * 0.25, "hours")

print("High Demand Duration:",
      len(high_demand) * 0.25, "hours")

print("\nMACHINERY COST ANALYSIS")

print("Machine Power:", MACHINE_POWER, "kW")
print("Operating Hours:", OPERATING_HOURS)
print("Energy Required:", machine_energy, "kWh")

print("Peak Hour Cost: Rs", peak_cost)
print("Off-Peak Cost: Rs", off_peak_cost)
print("Potential Savings: Rs", potential_savings)

print("Savings Percentage:",
      round(savings_percentage, 2), "%")

# 12. Display best operating window
print("\nRECOMMENDED OPERATING WINDOW")

if best_window:

    print("Start Time:", best_window["Start_Time"])
    print("End Time:", best_window["End_Time"])

    print("Average Demand:",
          round(best_window["Average_Demand_kW"], 2),
          "kW")

    print("Combined Peak with Machine:",
          round(best_window["Combined_Peak_kW"], 2),
          "kW")

    print("Estimated Operating Cost: Rs",
          round(best_window["Estimated_Cost"], 2))

else:

    print("No continuous low-demand window available.")

# 13. Save optimization results
Path("optimization_results").mkdir(exist_ok=True)

df.to_csv(
    "optimization_results/energy_recommendations.csv",
    index=False
)

low_demand.to_csv(
    "optimization_results/low_demand_periods.csv",
    index=False
)

high_demand.to_csv(
    "optimization_results/high_demand_periods.csv",
    index=False
)

# Save cost analysis
cost_analysis = pd.DataFrame([{
    "Machine_Power_kW": MACHINE_POWER,
    "Operating_Hours": OPERATING_HOURS,
    "Energy_Required_kWh": machine_energy,
    "Peak_Cost": peak_cost,
    "Off_Peak_Cost": off_peak_cost,
    "Potential_Savings": potential_savings,
    "Savings_Percentage": savings_percentage
}])

cost_analysis.to_csv(
    "optimization_results/cost_analysis.csv",
    index=False
)

# Save recommended operating window
window_columns = [
    "Start_Time",
    "End_Time",
    "Average_Demand_kW",
    "Combined_Peak_kW",
    "Estimated_Cost"
]

window_df = pd.DataFrame(
    [best_window] if best_window else [],
    columns=window_columns
)

window_df.to_csv(
    "optimization_results/best_operating_window.csv",
    index=False
)

# 14. Cost comparison graph
plt.figure(figsize=(8, 5))

plt.bar(
    ["Peak Hours", "Off-Peak Hours"],
    [peak_cost, off_peak_cost],
    color=["red", "green"]
)

plt.title("Machinery Operating Cost Comparison")
plt.ylabel("Electricity Cost (Rs)")
plt.tight_layout()
plt.show()

# 15. Recommended operating periods
plt.figure(figsize=(14, 6))

plt.plot(
    df["date"],
    df["Demand_kW"],
    color="blue",
    label="Predicted Demand"
)

plt.scatter(
    low_demand["date"],
    low_demand["Demand_kW"],
    color="green",
    label="Recommended Periods"
)

plt.scatter(
    high_demand["date"],
    high_demand["Demand_kW"],
    color="red",
    label="Peak Demand Periods"
)

if best_window:

    plt.axvspan(
        best_window["Start_Time"],
        best_window["End_Time"],
        color="green",
        alpha=0.15,
        label="Best Operating Window"
    )

plt.title("Intelligent Energy Optimization")
plt.xlabel("Date and Time")
plt.ylabel("Electricity Demand (kW)")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()

print("\nEnergy Optimization Completed Successfully!")
