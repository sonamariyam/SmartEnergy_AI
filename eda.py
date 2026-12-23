
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load dataset
df = pd.read_csv("Steel_industry_data.csv")

# Remove unnecessary spaces from column names
df.columns = df.columns.str.strip()

# 2. Basic dataset information
print("First 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

# 3. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 4. Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 5. Convert date column into datetime
df["date"] = pd.to_datetime(
    df["date"], dayfirst=True
)

# Sort dataset chronologically
df = df.sort_values("date")

# 6. Extract time-based features
df["Hour"] = df["date"].dt.hour
df["Day"] = df["date"].dt.day
df["Month"] = df["date"].dt.month
df["DayOfWeek"] = df["date"].dt.day_name()

# 7. Electricity consumption distribution
plt.figure(figsize=(10, 5))
sns.histplot(df["Usage_kWh"], bins=50, kde=True)
plt.title("Electricity Consumption Distribution")
plt.xlabel("Electricity Consumption (kWh)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# 8. Historical electricity consumption
plt.figure(figsize=(14, 5))
plt.plot(df["date"], df["Usage_kWh"])
plt.title("Historical Electricity Consumption")
plt.xlabel("Date")
plt.ylabel("Consumption (kWh)")
plt.tight_layout()
plt.show()

# 9. Hourly electricity consumption
hourly = df.groupby("Hour")["Usage_kWh"].mean()

plt.figure(figsize=(12, 5))
hourly.plot(kind="bar")
plt.title("Average Consumption by Hour")
plt.xlabel("Hour of the Day")
plt.ylabel("Average 15-Minute Consumption (kWh)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# 10. Daily electricity consumption
daily = df.resample("D", on="date")["Usage_kWh"].sum()

plt.figure(figsize=(14, 5))
daily.plot()
plt.title("Daily Electricity Consumption")
plt.xlabel("Date")
plt.ylabel("Total Consumption (kWh)")
plt.tight_layout()
plt.show()

# 11. Weekly electricity consumption
weekly = df.resample("W", on="date")["Usage_kWh"].sum()

plt.figure(figsize=(14, 5))
weekly.plot()
plt.title("Weekly Electricity Consumption")
plt.xlabel("Week")
plt.ylabel("Total Consumption (kWh)")
plt.tight_layout()
plt.show()

# 12. Monthly electricity consumption
monthly = df.groupby("Month")["Usage_kWh"].sum()

plt.figure(figsize=(12, 5))
monthly.plot(kind="bar")
plt.title("Monthly Electricity Consumption")
plt.xlabel("Month")
plt.ylabel("Total Consumption (kWh)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# 13. Day-wise electricity consumption
days = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

plt.figure(figsize=(12, 5))
sns.barplot(
    data=df,
    x="DayOfWeek",
    y="Usage_kWh",
    order=days,
    errorbar=None
)
plt.title("Day-wise Average Electricity Consumption")
plt.xlabel("Day of the Week")
plt.ylabel("Average Consumption (kWh)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# 14. Weekday vs Weekend consumption
plt.figure(figsize=(8, 5))
sns.barplot(
    data=df,
    x="WeekStatus",
    y="Usage_kWh",
    errorbar=None
)
plt.title("Weekday vs Weekend Electricity Consumption")
plt.ylabel("Average Consumption (kWh)")
plt.tight_layout()
plt.show()

# 15. Electricity consumption by load type
plt.figure(figsize=(8, 5))
sns.boxplot(
    data=df,
    x="Load_Type",
    y="Usage_kWh"
)
plt.title("Electricity Consumption by Load Type")
plt.xlabel("Load Type")
plt.ylabel("Consumption (kWh)")
plt.tight_layout()
plt.show()

# 16. Identify peak electricity consumption
peak_hour = hourly.idxmax()
peak_average = hourly.max()

print("\nPeak Consumption Hour:", peak_hour)
print("Average Consumption at Peak Hour:", peak_average, "kWh")

peak_record = df.loc[df["Usage_kWh"].idxmax()]

print("\nMaximum Electricity Consumption:")
print("Date and Time:", peak_record["date"])
print("Consumption:", peak_record["Usage_kWh"], "kWh")

# Convert 15-minute consumption to average demand in kW
df["Demand_kW"] = df["Usage_kWh"] * 4

print("Maximum Demand:", df["Demand_kW"].max(), "kW")

# 17. Correlation heatmap
numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(14, 8))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# 18. Outlier visualization
plt.figure(figsize=(10, 5))
sns.boxplot(x=df["Usage_kWh"])
plt.title("Electricity Consumption Outliers")
plt.xlabel("Consumption (kWh)")
plt.tight_layout()
plt.show()

# 19. Outlier detection using IQR
Q1 = df["Usage_kWh"].quantile(0.25)
Q3 = df["Usage_kWh"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = df[
    (df["Usage_kWh"] < lower_bound) |
    (df["Usage_kWh"] > upper_bound)
]

print("\nOutlier Analysis:")
print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)
print("Number of Potential Outliers:", len(outliers))

# 20. Visualize potential outliers
plt.figure(figsize=(14, 5))

plt.plot(
    df["date"],
    df["Usage_kWh"],
    label="Normal and Historical Consumption"
)

plt.scatter(
    outliers["date"],
    outliers["Usage_kWh"],
    color="red",
    label="Potential Outliers",
    s=10
)

plt.title("Potential Abnormal Electricity Consumption")
plt.xlabel("Date")
plt.ylabel("Consumption (kWh)")
plt.legend()
plt.tight_layout()
plt.show()

print("\nEDA Completed Successfully!")