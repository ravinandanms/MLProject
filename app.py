import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from model import train_model

def main():
    st.set_page_config(page_title="Energy Predictor", layout="centered")
    
    st.title("⚡ Energy Consumption Predictor")
    st.markdown("Enter the details below to predict energy usage.")
    
    # Load model (cached)
    @st.cache_resource
    def load_model():
        return train_model()

    with st.spinner("Training model..."):
        model, model_columns, _, _, unique_areas, unique_devices = load_model()

    # Form
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            date = st.date_input("Date")
            time = st.time_input("Time")
            occupancy = st.number_input("Occupancy (Number of people)", min_value=0, step=1, value=0)
            is_weekend = st.checkbox("Is it a Weekend?", value=False)
            
        with col2:
            area = st.selectbox("Area", unique_areas)
            device = st.selectbox("Device", unique_devices)
            
        submitted = st.form_submit_button("Predict Energy Consumption")
            
    if submitted:
        # Preprocessing inputs
        input_data = {
            "Day": date.day,
            "Month": date.month,
            "Year": date.year,
            "Time_minutes": time.hour * 60 + time.minute,
            "Occupancy": occupancy,
            "Is_Weekend": 1 if is_weekend else 0
        }

        # Create DataFrame with 0 for all model columns
        input_df = pd.DataFrame(columns=model_columns)
        input_df.loc[0] = 0

        # Set numerical/simple columns
        for col, val in input_data.items():
            if col in input_df.columns:
                input_df.loc[0, col] = val
        
        # Set dummy variables (One-Hot Encoding)
        # Area_*
        area_col = f"Area_{area}"
        if area_col in input_df.columns:
            input_df.loc[0, area_col] = 1
            
        # Device_*
        device_col = f"Device_{device}"
        if device_col in input_df.columns:
            input_df.loc[0, device_col] = 1
            
        # Ensure data types are consistent (float)
        input_df = input_df.astype(float)

        # Predict
        try:
            prediction = model.predict(input_df)[0]
            st.success(f"### Predicted Energy Consumption: **{prediction:.2f} kWh**")
        except Exception as e:
            st.error(f"An error occurred during prediction: {str(e)}")

    # Display Model Performance
    st.markdown("---")
    st.subheader("Model Performance")
    
    with st.spinner("Generating performance graph..."):
        # Get test data from the loaded model function (it returns 6 values)
        _, _, X_test, y_test, _, _ = load_model()
        
        # Generate predictions for the test set
        y_pred = model.predict(X_test)
        errors = abs(y_test - y_pred)
        
        # Plot
        fig, ax = plt.subplots()
        scatter = ax.scatter(
            y_test,
            y_pred,
            c=errors,
            cmap="viridis"
        )
        
        ax.set_xlabel("Actual Energy Consumption (kWh)")
        ax.set_ylabel("Predicted Energy Consumption (kWh)")
        ax.set_title("Actual vs Predicted Energy Consumption")
        fig.colorbar(scatter, label="Prediction Error")
        
        st.pyplot(fig)

if __name__ == "__main__":
    main()
