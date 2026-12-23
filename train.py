
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load preprocessed datasets
X_train = pd.read_csv("dataset/X_train.csv")
X_test = pd.read_csv("dataset/X_test.csv")

y_train = pd.read_csv("dataset/y_train.csv").values.ravel()
y_test = pd.read_csv("dataset/y_test.csv").values.ravel()

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# 2. Create models folder
Path("models").mkdir(exist_ok=True)

# 3. Time-series cross-validation
tscv = TimeSeriesSplit(n_splits=3)

# 4. Define machine learning models
models = {
    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        random_state=42,
        n_jobs=1
    ),

    "SVR": Pipeline([
        ("scaler", StandardScaler()),
        ("svr", SVR(cache_size=512))
    ])
}

# 5. Hyperparameter tuning
parameters = {
    "Decision Tree": {
        "max_depth": [5, 10, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [2, 5]
    },

    "Random Forest": {
        "n_estimators": [50, 100],
        "max_depth": [10, 20],
        "min_samples_split": [2, 5]
    },

    "SVR": {
        "svr__kernel": ["rbf", "linear"],
        "svr__C": [1, 10],
        "svr__epsilon": [0.1, 0.5],
        "svr__gamma": ["scale"]
    }
}

# Model filenames
filenames = {
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl",
    "SVR": "svr.pkl"
}

results = []
predictions = {}

best_model = None
best_model_name = None
best_cv_rmse = float("inf")

# 6. Train and evaluate each model
for name, model in models.items():

    print("\nTraining:", name)

    grid = GridSearchCV(
        estimator=model,
        param_grid=parameters[name],
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        n_jobs=2,
        verbose=1
    )

    grid.fit(X_train, y_train)

    trained_model = grid.best_estimator_

    print("Best Parameters:", grid.best_params_)

    # Cross-validation RMSE
    cv_rmse = -grid.best_score_

    # Test predictions
    y_pred = trained_model.predict(X_test)

    predictions[name] = y_pred

    # 7. Evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("CV RMSE:", cv_rmse)
    print("MAE:", mae)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R2 Score:", r2)

    results.append({
        "Model": name,
        "CV_RMSE": cv_rmse,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    })

    # 8. Save individual model
    joblib.dump(
        trained_model,
        "models/" + filenames[name]
    )

    # 9. Select best model using validation RMSE
    if cv_rmse < best_cv_rmse:
        best_cv_rmse = cv_rmse
        best_model = trained_model
        best_model_name = name

# 10. Save best model
joblib.dump(best_model, "models/best_model.pkl")

print("\nBest Model:", best_model_name)
print("Best Validation RMSE:", best_cv_rmse)

# Save model information
joblib.dump({
    "model_name": best_model_name,
    "features": X_train.columns.tolist(),
    "cv_rmse": best_cv_rmse
}, "models/model_info.pkl")

# 11. Model comparison
results_df = pd.DataFrame(results)

print("\nModel Performance Comparison:")
print(results_df)

results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)

# 12. RMSE comparison graph
plt.figure(figsize=(9, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="RMSE"
)

plt.title("RMSE Comparison")
plt.ylabel("RMSE")
plt.tight_layout()
plt.show()

# 13. R2 Score comparison graph
plt.figure(figsize=(9, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="R2"
)

plt.title("R2 Score Comparison")
plt.ylabel("R2 Score")
plt.tight_layout()
plt.show()

# 14. Actual vs Predicted consumption
for name, y_pred in predictions.items():

    plt.figure(figsize=(14, 5))

    plt.plot(
        y_test[:96],
        label="Actual Consumption"
    )

    plt.plot(
        y_pred[:96],
        label="Predicted Consumption"
    )

    plt.title(f"Actual vs Predicted - {name}")
    plt.xlabel("15-Minute Intervals")
    plt.ylabel("Electricity Consumption (kWh)")
    plt.legend()
    plt.tight_layout()
    plt.show()

print("\nModel Training Completed Successfully!")
