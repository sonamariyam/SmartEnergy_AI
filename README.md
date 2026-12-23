
# ⚡ SmartEnergy AI

## Industrial Electricity Demand Forecasting and Intelligent Peak Load Management System

### 📌 Project Overview

SmartEnergy AI is a machine learning-based industrial energy management system designed to predict future electricity consumption, identify peak demand periods, detect abnormal energy usage, and provide energy optimization recommendations.

### 🎯 Objectives

- Predict industrial electricity demand.
- Identify peak electricity consumption periods.
- Detect abnormal electricity consumption.
- Optimize industrial energy usage.
- Compare machine learning model performance.

### 🚀 Key Features

- Next 24-hour, 7-day and 30-day electricity forecasting.
- Intelligent peak load management.
- Low, Medium and High demand classification.
- Abnormal consumption detection and alerts.
- Energy cost optimization.
- Interactive Streamlit dashboard.
- Machine learning model performance comparison.

### 🤖 Machine Learning Algorithms

- Decision Tree Regressor
- Random Forest Regressor
- Support Vector Regression (SVR)

**Best Performing Model:** Random Forest Regressor

### 📊 Dataset

- **Dataset:** Steel Industry Energy Consumption Dataset
- **Source:** UCI Machine Learning Repository
- **Records:** 35,040
- **Time Interval:** 15 minutes
- **Target Variable:** Usage_kWh

[Dataset Link](https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption)

### 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Plotly
- Streamlit
- Joblib

### 📈 Model Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### 📂 Project Structure

```text
SmartEnergy_AI/
├── dataset/
├── models/
├── forecasts/
├── peak_results/
├── anomaly_results/
├── optimization_results/
├── eda.py
├── preprocessing.py
├── train.py
├── forecasting.py
├── peak_detection.py
├── anomaly_detection.py
├── energy_optimization.py
├── app.py
├── requirements.txt
└── README.md
```

### ⚙️ Installation and Execution

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Place Steel_industry_data.csv inside the dataset folder.

Execute the project:

```bash
python preprocessing.py
python train.py
python forecasting.py
python peak_detection.py
python anomaly_detection.py
python energy_optimization.py
streamlit run app.py
```

### 🏭 Real-World Applications

- Industrial electricity demand forecasting.
- Smart energy management.
- Peak load monitoring.
- Electricity cost estimation.
- Abnormal energy consumption monitoring.

### 📝 Limitations

Long-term forecast accuracy requires separate validation. Electricity cost savings are estimates based on assumed or user-entered tariffs.

### 👩‍💻 Author

**Sona Mariyam John**

[GitHub Profile](https://github.com/sonamariyam)
