import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score   
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

def train_model():
    df = pd.read_csv("factory_energy_consumption.xlsx")
    df.dropna(inplace=True)

    # Convert Date
    # The new file format is YYYY-MM-DD based on the view_file output (2026-02-01)
    df["Date"] = pd.to_datetime(df["Date"])
    df["Day"] = df["Date"].dt.day
    df["Month"] = df["Date"].dt.month
    df["Year"] = df["Date"].dt.year
    df.drop("Date", axis=1, inplace=True)

    # Convert 'Time' column to numerical representation (minutes from midnight)
    df['Time_minutes'] = df['Time'].apply(lambda x: int(x.split(':')[0]) * 60 + int(x.split(':')[1]))
    df.drop('Time', axis=1, inplace=True)

    # Handle Is_Weekend (Boolean to int)
    if 'Is_Weekend' in df.columns:
        df['Is_Weekend'] = df['Is_Weekend'].astype(int)

    # Drop leakage/irrelevant columns if they exist
    for col in ['Cost_INR', 'Energy_per_Person', 'Hour']:
        if col in df.columns:
            df.drop(col, axis=1, inplace=True)

    # Get unique values for UI before encoding
    unique_areas = sorted(df['Area'].unique().tolist())
    unique_devices = sorted(df['Device'].unique().tolist())

    # One-hot encode 'Area' and 'Device'
    df = pd.get_dummies(df, columns=["Area"], drop_first=True)
    df = pd.get_dummies(df, columns=['Device'], drop_first=True)

    # Return model and model columns
    # Features & target
    X = df.drop("Energy_kWh", axis=1)
    y = df["Energy_kWh"]
    
    model_columns = X.columns
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    
    return model, model_columns, X_test, y_test, unique_areas, unique_devices


if __name__ == "__main__":
    model, _, X_test, y_test, _, _ = train_model()
    
    y_pred = model.predict(X_test)
    print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
    print("R² Score:", r2_score(y_test, y_pred))
    errors = abs(y_test - y_pred)

    plt.figure()
    scatter = plt.scatter(
        y_test,
        y_pred,
        c=errors,
        cmap="viridis"
    )

    plt.xlabel("Actual Energy Consumption (kWh)")
    plt.ylabel("Predicted Energy Consumption (kWh)")
    plt.title("Actual vs Predicted Energy Consumption (Colored by Error)")
    plt.colorbar(scatter, label="Prediction Error")
    plt.show()