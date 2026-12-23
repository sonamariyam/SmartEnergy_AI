
import pandas as pd
import numpy as np
from pathlib import Path

# 1. Load dataset
df = pd.read_csv("Steel_industry_data.csv")

# 2. Remove spaces from column names
df.columns = df.columns.str.strip()

print("Original Dataset Shape:", df.shape)

# 3. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 4. Remove duplicate records
df = df.drop_duplicates()

# 5. Convert date column into datetime
df["date"] = pd.to_datetime(
    df["date"],
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)

# Remove invalid dates
df = df.dropna(subset=["date"])

# 6. Sort dataset chronologically
df = df.sort_values("date")

# Remove duplicate timestamps
df = df.drop_duplicates(subset=["date"])

# 7. Select required columns
df = df[["date", "Usage_kWh"]].copy()

# Convert consumption into numeric format
df["Usage_kWh"] = pd.to_numeric(
    df["Usage_kWh"], errors="coerce"
)

# Replace invalid consumption values
df.loc[df["Usage_kWh"] < 0, "Usage_kWh"] = np.nan

# Maintain regular 15-minute intervals
df = df.set_index("date").asfreq("15min")

# 8. Handle missing values using past observations
df["Usage_kWh"] = df["Usage_kWh"].ffill()

df = df.reset_index()

# 9. Feature engineering
df["Hour"] = df["date"].dt.hour
df["Minute"] = df["date"].dt.minute
df["Day"] = df["date"].dt.day
df["Month"] = df["date"].dt.month
df["DayOfWeek"] = df["date"].dt.dayofweek

# Weekend indicator
df["IsWeekend"] = (
    df["DayOfWeek"] >= 5
).astype(int)

# 10. Create lag features

# Previous 15-minute consumption
df["Lag_1"] = df["Usage_kWh"].shift(1)

# Previous 1-hour consumption
df["Lag_4"] = df["Usage_kWh"].shift(4)

# Previous day consumption
df["Lag_96"] = df["Usage_kWh"].shift(96)

# Previous week consumption
df["Lag_672"] = df["Usage_kWh"].shift(672)

# 11. Create rolling average features

# Previous 1-hour average
df["Rolling_Mean_4"] = (
    df["Usage_kWh"].shift(1).rolling(4).mean()
)

# Previous 24-hour average
df["Rolling_Mean_96"] = (
    df["Usage_kWh"].shift(1).rolling(96).mean()
)

# Previous 7-day average
df["Rolling_Mean_672"] = (
    df["Usage_kWh"].shift(1).rolling(672).mean()
)

# 12. Remove missing values created by lag features
df = df.dropna().reset_index(drop=True)

# 13. Display preprocessed dataset
print("\nPreprocessed Dataset:")
print(df.head())

print("\nFinal Dataset Shape:", df.shape)

print("\nFinal Missing Values:")
print(df.isnull().sum())

# 14. Define input features and target variable
X = df.drop(columns=["date", "Usage_kWh"])
y = df["Usage_kWh"]

print("\nInput Features:")
print(X.columns.tolist())

print("\nTarget Variable: Usage_kWh")

# 15. Chronological train-test split
# 80% training and 20% testing

split_index = int(len(df) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nTraining Period:")
print(df["date"].iloc[0])
print(df["date"].iloc[split_index - 1])

print("\nTesting Period:")
print(df["date"].iloc[split_index])
print(df["date"].iloc[-1])

# 16. Save preprocessed datasets
Path("dataset").mkdir(exist_ok=True)

df.to_csv(
    "dataset/preprocessed_data.csv", index=False
)

X_train.to_csv(
    "dataset/X_train.csv", index=False
)

X_test.to_csv(
    "dataset/X_test.csv", index=False
)

y_train.to_csv(
    "dataset/y_train.csv", index=False
)

y_test.to_csv(
    "dataset/y_test.csv", index=False
)

print("\nPreprocessing Completed Successfully!")
print("Preprocessed datasets saved.")