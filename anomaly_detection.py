
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit

# 1. Load trained model
model = joblib.load("models/best_model.pkl")

model_info = joblib.load("models/model_info.pkl")

print("Selected Model:", model_info["model_name"])

# 2. Load preprocessed dataset
df = pd.read_csv("dataset/preprocessed_data.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# 3. Load training and testing datasets
X_train = pd.read_csv("dataset/X_train.csv")
X_test = pd.read_csv("dataset/X_test.csv")

y_train = pd.read_csv(
    "dataset/y_train.csv"
).values.ravel()

y_test = pd.read_csv(
    "dataset/y_test.csv"
).values.ravel()

# 4. Calculate validation prediction errors
tscv = TimeSeriesSplit(n_splits=3)

validation_errors = []

for train_index, val_index in tscv.split(X_train):

    validation_model = clone(model)

    validation_model.fit(
        X_train.iloc[train_index],
        y_train[train_index]
    )

    val_predictions = validation_model.predict(
        X_train.iloc[val_index]
    )

    errors = np.abs(
        y_train[val_index] - val_predictions
    )

    validation_errors.extend(errors)

# 5. Calculate anomaly threshold
threshold = np.percentile(validation_errors, 95)

print("\nAnomaly Threshold:",
      round(threshold, 2), "kWh")

# 6. Anomaly detection function
def detect_anomaly(actual, predicted, threshold):

    error = abs(actual - predicted)

    if error > threshold:

        if actual > predicted:
            return "Abnormally High Consumption"

        else:
            return "Abnormally Low Consumption"

    return "Normal"


# 7. Predict test data
y_pred = model.predict(X_test)

# 8. Create result dataframe
results = pd.DataFrame({

    "date": df["date"].iloc[
        len(X_train):
    ].values,

    "Actual_Usage_kWh": y_test,

    "Predicted_Usage_kWh": y_pred

})

# 9. Calculate prediction errors
results["Error_kWh"] = (
    results["Actual_Usage_kWh"] -
    results["Predicted_Usage_kWh"]
)

results["Absolute_Error"] = (
    results["Error_kWh"].abs()
)

# 10. Detect abnormal consumption
results["Status"] = results.apply(

    lambda row: detect_anomaly(
        row["Actual_Usage_kWh"],
        row["Predicted_Usage_kWh"],
        threshold
    ),

    axis=1
)

# 11. Generate alerts
results["Alert"] = np.where(

    results["Status"] != "Normal",

    "Energy Consumption Alert",

    "No Alert"
)

# 12. Extract detected anomalies
anomalies = results[
    results["Status"] != "Normal"
].copy()

# 13. Display results
print("\nAnomaly Detection Results:")
print(results.head())

print("\nTotal Records:", len(results))

print("Normal Records:",
      len(results) - len(anomalies))

print("Abnormal Records:", len(anomalies))

print("\nConsumption Status:")
print(results["Status"].value_counts())

print("\nDetected Anomalies:")
print(anomalies.head(10))

# 14. Save results
Path("anomaly_results").mkdir(exist_ok=True)

results.to_csv(
    "anomaly_results/anomaly_detection.csv",
    index=False
)

anomalies.to_csv(
    "anomaly_results/anomaly_alerts.csv",
    index=False
)

joblib.dump(
    float(threshold),
    "models/anomaly_threshold.pkl"
)

# 15. Actual vs predicted consumption graph
plt.figure(figsize=(15, 6))

plt.plot(
    results["date"],
    results["Actual_Usage_kWh"],
    label="Actual Consumption",
    color="blue",
    alpha=0.7
)

plt.plot(
    results["date"],
    results["Predicted_Usage_kWh"],
    label="Predicted Consumption",
    color="green",
    alpha=0.7
)

plt.scatter(
    anomalies["date"],
    anomalies["Actual_Usage_kWh"],
    color="red",
    label="Detected Anomalies",
    s=20
)

plt.title("Industrial Electricity Anomaly Detection")
plt.xlabel("Date")
plt.ylabel("Electricity Consumption (kWh)")
plt.legend()
plt.tight_layout()
plt.show()

# 16. Prediction error visualization
plt.figure(figsize=(14, 5))

plt.plot(
    results["date"],
    results["Absolute_Error"],
    label="Prediction Error"
)

plt.axhline(
    y=threshold,
    color="red",
    linestyle="--",
    label="Anomaly Threshold"
)

plt.title("Electricity Consumption Error Analysis")
plt.xlabel("Date")
plt.ylabel("Absolute Error (kWh)")
plt.legend()
plt.tight_layout()
plt.show()

# 17. Normal vs abnormal consumption chart
plt.figure(figsize=(9, 5))

results["Status"].value_counts().plot(
    kind="bar",
    color="steelblue"
)

plt.title("Electricity Consumption Status")
plt.xlabel("Status")
plt.ylabel("Number of Records")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()

print("\nAnomaly Detection Completed Successfully!")
