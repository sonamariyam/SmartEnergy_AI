
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="SmartEnergy AI",
    page_icon="⚡",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .stApp {
        background-color: #0f172a;
        color: #f8fafc;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
    }

    [data-testid="stMetric"] {
        background-color: #1e293b;
        border: 1px solid #334155;
        padding: 20px;
        border-radius: 12px;
    }

    h1, h2, h3 {
        color: #38bdf8;
    }

    [data-testid="stMetricValue"] {
        color: #38bdf8;
    }

    .stButton > button {
        background-color: #0284c7;
        color: white;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# Load CSV files
@st.cache_data
def load_data(path):

    data = pd.read_csv(path)

    if "date" in data.columns:
        data["date"] = pd.to_datetime(data["date"])

    return data


# Load required files
try:

    historical = load_data(
        "dataset/preprocessed_data.csv"
    )

    forecast24 = load_data(
        "forecasts/forecast_24hours.csv"
    )

    forecast7 = load_data(
        "forecasts/forecast_7days.csv"
    )

    forecast30 = load_data(
        "forecasts/forecast_30days.csv"
    )

    peak24 = load_data(
        "peak_results/peak_24hours.csv"
    )

    anomaly = load_data(
        "anomaly_results/anomaly_detection.csv"
    )

    alerts = load_data(
        "anomaly_results/anomaly_alerts.csv"
    )

    optimization = load_data(
        "optimization_results/energy_recommendations.csv"
    )

    comparison = load_data(
        "models/model_comparison.csv"
    )

    best_window = load_data(
        "optimization_results/best_operating_window.csv"
    )

    model_info = joblib.load(
        "models/model_info.pkl"
    )

except FileNotFoundError as e:

    st.error(f"Required file missing: {e.filename}")
    st.stop()


# Sidebar
st.sidebar.title("⚡ SmartEnergy AI")

st.sidebar.caption(
    "Industrial Energy Management System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home Dashboard",
        "Historical Energy Analysis",
        "Electricity Forecasting",
        "Peak Load Management",
        "Anomaly Detection",
        "Energy Optimization",
        "Model Comparison"
    ]
)

st.sidebar.divider()

st.sidebar.success(
    f"Best Model: {model_info['model_name']}"
)

st.sidebar.info(
    "AI-Powered Industrial Energy Analytics"
)

# Common forecast information
st.sidebar.caption(
    f"Forecast starts: {forecast24['date'].min()}"
)


# =====================================
# PAGE 1: HOME DASHBOARD
# =====================================

if page == "Home Dashboard":

    st.title("⚡ SmartEnergy AI")

    st.subheader(
        "Industrial Electricity Demand Forecasting "
        "and Intelligent Peak Load Management"
    )

    st.caption(
        "Forecasts are generated from the last "
        "available historical timestamp."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Next 24 Hours",
        f"{forecast24['Predicted_Usage_kWh'].sum():,.2f} kWh"
    )

    col2.metric(
        "Next 7 Days",
        f"{forecast7['Predicted_Usage_kWh'].sum():,.2f} kWh"
    )

    col3.metric(
        "Next 30 Days",
        f"{forecast30['Predicted_Usage_kWh'].sum():,.2f} kWh"
    )

    col4.metric(
        "Peak Demand",
        f"{peak24['Demand_kW'].max():.2f} kW"
    )

    st.divider()

    st.subheader("Next 24-Hour Electricity Forecast")

    fig = px.area(
        forecast24,
        x="date",
        y="Predicted_Usage_kWh",
        template="plotly_dark",
        color_discrete_sequence=["#38bdf8"]
    )

    fig.update_layout(
        xaxis_title="Date and Time",
        yaxis_title="Electricity Consumption (kWh)"
    )

    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Demand Distribution")

        fig = px.pie(
            peak24,
            names="Demand_Level",
            hole=0.5,
            template="plotly_dark",
            color="Demand_Level",
            color_discrete_map={
                "Low": "#22c55e",
                "Medium": "#f59e0b",
                "High": "#ef4444"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        st.subheader("System Alerts")

        high_count = (
            peak24["Demand_Level"] == "High"
        ).sum()

        st.metric(
            "Predicted Peak Load Intervals",
            int(high_count)
        )

        st.metric(
            "Historical Anomaly Alerts",
            len(alerts)
        )

        if high_count > 0:

            st.warning(
                "High electricity demand is predicted."
            )

        else:

            st.success(
                "No high demand periods predicted."
            )


# =====================================
# PAGE 2: HISTORICAL ENERGY ANALYSIS
# =====================================

elif page == "Historical Energy Analysis":

    st.title("📊 Historical Energy Analysis")

    period = st.selectbox(
        "Select Analysis Period",
        ["Hourly", "Daily", "Weekly", "Monthly"]
    )

    frequency = {
        "Hourly": "h",
        "Daily": "D",
        "Weekly": "W",
        "Monthly": "MS"
    }

    grouped = (
        historical
        .set_index("date")["Usage_kWh"]
        .resample(frequency[period])
        .sum()
        .reset_index()
    )

    fig = px.line(
        grouped,
        x="date",
        y="Usage_kWh",
        title=f"{period} Electricity Consumption",
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            historical,
            x="Usage_kWh",
            nbins=50,
            title="Consumption Distribution",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        hourly = (
            historical.groupby("Hour")["Usage_kWh"]
            .mean()
            .reset_index()
        )

        fig = px.bar(
            hourly,
            x="Hour",
            y="Usage_kWh",
            title="Average Consumption by Hour",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Historical Dataset")

    st.dataframe(
        historical,
        use_container_width=True
    )


# =====================================
# PAGE 3: ELECTRICITY FORECASTING
# =====================================

elif page == "Electricity Forecasting":

    st.title("🔮 Electricity Demand Forecasting")

    period = st.selectbox(
        "Select Forecast Period",
        [
            "Next 24 Hours",
            "Next 7 Days",
            "Next 30 Days"
        ]
    )

    forecast_mapping = {
        "Next 24 Hours": forecast24,
        "Next 7 Days": forecast7,
        "Next 30 Days": forecast30
    }

    selected = forecast_mapping[period].copy()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Predicted Consumption",
        f"{selected['Predicted_Usage_kWh'].sum():,.2f} kWh"
    )

    col2.metric(
        "Maximum Interval Consumption",
        f"{selected['Predicted_Usage_kWh'].max():.2f} kWh"
    )

    col3.metric(
        "Average Interval Consumption",
        f"{selected['Predicted_Usage_kWh'].mean():.2f} kWh"
    )

    fig = px.line(
        selected,
        x="date",
        y="Predicted_Usage_kWh",
        title=period + " Electricity Forecast",
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

    if period != "Next 24 Hours":

        daily = (
            selected
            .set_index("date")["Predicted_Usage_kWh"]
            .resample("D")
            .sum()
            .reset_index()
        )

        fig = px.bar(
            daily,
            x="date",
            y="Predicted_Usage_kWh",
            title="Daily Forecasted Consumption",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Forecast Results")

    st.dataframe(selected, use_container_width=True)

    st.download_button(
        "Download Forecast Report",
        selected.to_csv(index=False),
        file_name="electricity_forecast.csv",
        mime="text/csv"
    )


# =====================================
# PAGE 4: PEAK LOAD MANAGEMENT
# =====================================

elif page == "Peak Load Management":

    st.title("⚡ Intelligent Peak Load Management")

    period = st.selectbox(
        "Select Forecast Period",
        ["24hours", "7days", "30days"]
    )

    peak = load_data(
        f"peak_results/peak_{period}.csv"
    )

    peak_record = peak.loc[
        peak["Demand_kW"].idxmax()
    ]

    high = peak[
        peak["Demand_Level"] == "High"
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Maximum Predicted Demand",
        f"{peak_record['Demand_kW']:.2f} kW"
    )

    col2.metric(
        "Peak Demand Time",
        peak_record["date"].strftime(
            "%d %b %H:%M"
        )
    )

    col3.metric(
        "High Demand Duration",
        f"{len(high) * 0.25:.2f} hours"
    )

    fig = px.scatter(
        peak,
        x="date",
        y="Demand_kW",
        color="Demand_Level",
        template="plotly_dark",
        color_discrete_map={
            "Low": "#22c55e",
            "Medium": "#f59e0b",
            "High": "#ef4444"
        },
        title="Predicted Electricity Demand Levels"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Peak Load Alerts")

    if high.empty:

        st.success("No peak load alerts.")

    else:

        st.warning(
            f"{len(high)} high-demand intervals detected."
        )

        st.dataframe(
            high,
            use_container_width=True
        )

    st.download_button(
        "Download Peak Load Report",
        peak.to_csv(index=False),
        file_name="peak_load_report.csv",
        mime="text/csv"
    )


# =====================================
# PAGE 5: ANOMALY DETECTION
# =====================================

elif page == "Anomaly Detection":

    st.title("🚨 Abnormal Electricity Consumption")

    st.caption(
        "Historical anomaly analysis using "
        "actual and predicted consumption."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Records",
        len(anomaly)
    )

    col2.metric(
        "Normal Records",
        len(anomaly) - len(alerts)
    )

    col3.metric(
        "Detected Anomalies",
        len(alerts)
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=anomaly["date"],
        y=anomaly["Actual_Usage_kWh"],
        mode="lines",
        name="Actual Consumption"
    ))

    fig.add_trace(go.Scatter(
        x=anomaly["date"],
        y=anomaly["Predicted_Usage_kWh"],
        mode="lines",
        name="Predicted Consumption"
    ))

    fig.add_trace(go.Scatter(
        x=alerts["date"],
        y=alerts["Actual_Usage_kWh"],
        mode="markers",
        name="Detected Anomalies",
        marker=dict(color="red", size=7)
    ))

    fig.update_layout(
        template="plotly_dark",
        title="Electricity Consumption Anomaly Detection",
        yaxis_title="Consumption (kWh)"
    )

    st.plotly_chart(fig, use_container_width=True)

    fig = px.histogram(
        anomaly,
        x="Status",
        color="Status",
        title="Consumption Status Distribution",
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Abnormal Consumption Alerts")

    st.dataframe(
        alerts,
        use_container_width=True
    )

    st.download_button(
        "Download Anomaly Report",
        alerts.to_csv(index=False),
        file_name="anomaly_report.csv",
        mime="text/csv"
    )


# =====================================
# PAGE 6: ENERGY OPTIMIZATION
# =====================================

elif page == "Energy Optimization":

    st.title("🌱 Intelligent Energy Optimization")

    st.subheader("Machinery Cost Saving Calculator")

    col1, col2 = st.columns(2)

    with col1:

        machine_power = st.number_input(
            "Machine Power (kW)",
            min_value=1.0,
            value=50.0
        )

        operating_hours = st.slider(
            "Daily Operating Hours",
            min_value=1,
            max_value=24,
            value=4
        )

    with col2:

        peak_tariff = st.number_input(
            "Peak Tariff (Rs/kWh)",
            min_value=0.0,
            value=10.0
        )

        offpeak_tariff = st.number_input(
            "Off-Peak Tariff (Rs/kWh)",
            min_value=0.0,
            value=6.0
        )

    energy = machine_power * operating_hours

    peak_cost = energy * peak_tariff

    offpeak_cost = energy * offpeak_tariff

    savings = peak_cost - offpeak_cost

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Peak Operating Cost",
        f"₹{peak_cost:,.2f}"
    )

    col2.metric(
        "Off-Peak Operating Cost",
        f"₹{offpeak_cost:,.2f}"
    )

    col3.metric(
        "Potential Daily Savings",
        f"₹{savings:,.2f}"
    )

    cost_df = pd.DataFrame({
        "Period": ["Peak", "Off-Peak"],
        "Cost": [peak_cost, offpeak_cost]
    })

    fig = px.bar(
        cost_df,
        x="Period",
        y="Cost",
        color="Period",
        template="plotly_dark",
        title="Electricity Cost Comparison",
        color_discrete_map={
            "Peak": "#ef4444",
            "Off-Peak": "#22c55e"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Savings are simulated using entered tariffs. "
        "Demand charges and other fees are excluded."
    )

    st.subheader("Recommended Operating Window")

    # Find suitable operating window
    # using current user inputs

    intervals = operating_hours * 4

    data = optimization.sort_values(
        "date"
    ).reset_index(drop=True)

    candidates = []

    for i in range(len(data) - intervals + 1):

        window = data.iloc[i:i + intervals]

        if not (window["Demand_Level"] == "Low").all():
            continue

        gaps = window["date"].diff().dropna()

        if not (
            gaps == pd.Timedelta(minutes=15)
        ).all():
            continue

        candidates.append({
            "start": window["date"].iloc[0],
            "end": window["date"].iloc[-1]
                   + pd.Timedelta(minutes=15),
            "average": window["Demand_kW"].mean(),
            "combined_peak": (
                window["Demand_kW"].max()
                + machine_power
            )
        })

    if candidates:

        best = min(
            candidates,
            key=lambda x: x["average"]
        )

        st.success(
            f"Recommended window: "
            f"{best['start']} to {best['end']}"
        )

        st.metric(
            "Estimated Combined Peak Demand",
            f"{best['combined_peak']:.2f} kW"
        )

    else:

        st.warning(
            "No continuous low-demand window "
            "matches the selected operating duration."
        )

    st.caption(
        "Check factory power capacity, actual tariffs "
        "and production constraints before rescheduling."
    )

    st.subheader("Energy Saving Recommendations")

    st.dataframe(
        optimization[
            [
                "date",
                "Demand_kW",
                "Demand_Level",
                "Recommendation"
            ]
        ],
        use_container_width=True
    )


# =====================================
# PAGE 7: MODEL COMPARISON
# =====================================

elif page == "Model Comparison":

    st.title("🤖 Machine Learning Model Comparison")

    st.success(
        f"Best Performing Model: "
        f"{model_info['model_name']}"
    )

    st.subheader("Model Evaluation Results")

    st.dataframe(
        comparison,
        use_container_width=True
    )

    metric = st.selectbox(
        "Select Evaluation Metric",
        ["MAE", "MSE", "RMSE", "R2", "CV_RMSE"]
    )

    fig = px.bar(
        comparison,
        x="Model",
        y=metric,
        color="Model",
        text_auto=".4f",
        title=f"{metric} Comparison",
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Actual vs Predicted Consumption")

    selected_model = st.selectbox(
        "Select Machine Learning Model",
        ["Decision Tree", "Random Forest", "SVR"]
    )

    model_paths = {
        "Decision Tree": "models/decision_tree.pkl",
        "Random Forest": "models/random_forest.pkl",
        "SVR": "models/svr.pkl"
    }

    selected_estimator = joblib.load(
        model_paths[selected_model]
    )

    X_test = load_data("dataset/X_test.csv")

    y_test = load_data(
        "dataset/y_test.csv"
    ).values.ravel()

    predictions = selected_estimator.predict(
        X_test.iloc[:96]
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        y=y_test[:96],
        name="Actual Consumption"
    ))

    fig.add_trace(go.Scatter(
        y=predictions,
        name="Predicted Consumption"
    ))

    fig.update_layout(
        template="plotly_dark",
        title=f"Actual vs Predicted - {selected_model}",
        xaxis_title="15-Minute Intervals",
        yaxis_title="Consumption (kWh)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "These metrics measure one-step-ahead "
        "prediction performance. Multi-step forecast "
        "accuracy requires separate validation."
    )


# Footer
st.divider()

st.caption(
    "SmartEnergy AI | Industrial Electricity "
    "Forecasting & Intelligent Energy Management"
)
