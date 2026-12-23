
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Load the best model
model = joblib.load("models/best_model.pkl")

# Load model information
model_info = joblib.load("models/model_info.pkl")

features = model_info["features"]

print("Best Model:", model_info["model_name"])

# 2. Load preprocessed dataset
df = pd.read_csv("dataset/preprocessed_data.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# 3. Recursive forecasting function
def forecast_electricity(steps):

    history = df["Usage_kWh"].tolist()
    last_date = df["date"].iloc[-1]

    future_predictions = []

    for i in range(steps):

        # Generate next timestamp
        next_date = last_date + pd.Timedelta(
            minutes=15
        )

        # Create input features
        input_data = {
            "Hour": next_date.hour,
            "Minute": next_date.minute,
            "Day": next_date.day,
            "Month": next_date.month,
            "DayOfWeek": next_date.dayofweek,

            "IsWeekend": int(
                next_date.dayofweek >= 5
            ),

            "Lag_1": history[-1],
            "Lag_4": history[-4],
            "Lag_96": history[-96],
            "Lag_672": history[-672],

            "Rolling_Mean_4": np.mean(
                history[-4:]
            ),

            "Rolling_Mean_96": np.mean(
                history[-96:]
            ),

            "Rolling_Mean_672": np.mean(
                history[-672:]
            )
        }

        # Convert into DataFrame
        input_df = pd.DataFrame([input_data])

        # Maintain training feature order
        input_df = input_df[features]

        # Predict electricity consumption
        prediction = model.predict(input_df)[0]

        # Prevent negative consumption
        prediction = max(0, prediction)

        # Store prediction
        future_predictions.append({
            "date": next_date,
            "Predicted_Usage_kWh": prediction
        })

        # Add prediction to history
        history.append(prediction)

        last_date = next_date

    return pd.DataFrame(future_predictions)


if __name__ == "__main__":

    # 4. Generate 30-day forecast
    forecast_30days = forecast_electricity(2880)

    # Extract shorter forecast periods
    forecast_24hours = forecast_30days.iloc[:96].copy()
    forecast_7days = forecast_30days.iloc[:672].copy()

    # 5. Create forecast folder
    Path("forecasts").mkdir(exist_ok=True)

    # 6. Save forecast results
    forecast_24hours.to_csv(
        "forecasts/forecast_24hours.csv",
        index=False
    )

    forecast_7days.to_csv(
        "forecasts/forecast_7days.csv",
        index=False
    )

    forecast_30days.to_csv(
        "forecasts/forecast_30days.csv",
        index=False
    )

    # 7. Display predictions
    print("\nNext 24 Hours Forecast:")
    print(forecast_24hours.head())

    print("\nNext 7 Days Forecast:")
    print(forecast_7days.head())

    print("\nNext 30 Days Forecast:")
    print(forecast_30days.head())

    # 8. Calculate total electricity consumption
    print("\nPredicted Total Consumption:")

    print(
        "Next 24 Hours:",
        round(
            forecast_24hours[
                "Predicted_Usage_kWh"
            ].sum(), 2
        ),
        "kWh"
    )

    print(
        "Next 7 Days:",
        round(
            forecast_7days[
                "Predicted_Usage_kWh"
            ].sum(), 2
        ),
        "kWh"
    )

    print(
        "Next 30 Days:",
        round(
            forecast_30days[
                "Predicted_Usage_kWh"
            ].sum(), 2
        ),
        "kWh"
    )

    # 9. Next 24-hour forecast graph
    plt.figure(figsize=(14, 5))

    plt.plot(
        forecast_24hours["date"],
        forecast_24hours["Predicted_Usage_kWh"],
        color="blue"
    )

    plt.title("Next 24 Hours Electricity Forecast")
    plt.xlabel("Date and Time")
    plt.ylabel("Electricity Consumption (kWh)")
    plt.xticks(rotation=45)
    plt.grid()
    plt.tight_layout()
    plt.show()

    # 10. Next 7-day forecast graph
    plt.figure(figsize=(14, 5))

    plt.plot(
        forecast_7days["date"],
        forecast_7days["Predicted_Usage_kWh"],
        color="green"
    )

    plt.title("Next 7 Days Electricity Forecast")
    plt.xlabel("Date")
    plt.ylabel("Electricity Consumption (kWh)")
    plt.xticks(rotation=45)
    plt.grid()
    plt.tight_layout()
    plt.show()

    # 11. Next 30-day forecast graph
    plt.figure(figsize=(14, 5))

    plt.plot(
        forecast_30days["date"],
        forecast_30days["Predicted_Usage_kWh"],
        color="orange"
    )

    plt.title("Next 30 Days Electricity Forecast")
    plt.xlabel("Date")
    plt.ylabel("Electricity Consumption (kWh)")
    plt.xticks(rotation=45)
    plt.grid()
    plt.tight_layout()
    plt.show()

    print("\nElectricity Forecasting Completed!")
