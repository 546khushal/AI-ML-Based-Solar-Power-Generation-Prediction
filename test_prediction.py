# test_prediction.py
import joblib
import pandas as pd
import numpy as np
import os

def test_model():
    """
    Tests the trained model with various scenarios to ensure it's working
    as expected and provides a sanity check on the predictions.
    """
    try:
        model_data = joblib.load('solar_power_model.joblib')
        model = model_data['model']
        feature_names = model_data['feature_names']
    except FileNotFoundError:
        print("Model file not found. Please run `python train_model.py` first.")
        return
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    print("Feature Names:", feature_names)

    # Define a set of diverse test cases
    test_cases = [
        {'irradiance': 800, 'temperature': 30, 'cloud_cover': 10, 'surface_area': 15, 'efficiency': 0.20, 'tilt_angle': 25, 'azimuth': 180, 'hour_of_day': 12, 'day_of_year': 180},
        {'irradiance': 150, 'temperature': 15, 'cloud_cover': 90, 'surface_area': 10, 'efficiency': 0.18, 'tilt_angle': 10, 'azimuth': 90, 'hour_of_day': 16, 'day_of_year': 300},
        {'irradiance': 600, 'temperature': 22, 'cloud_cover': 30, 'surface_area': 20, 'efficiency': 0.22, 'tilt_angle': 35, 'azimuth': 180, 'hour_of_day': 10, 'day_of_year': 90},
        {'irradiance': 0, 'temperature': 10, 'cloud_cover': 100, 'surface_area': 5, 'efficiency': 0.19, 'tilt_angle': 45, 'azimuth': 180, 'hour_of_day': 23, 'day_of_year': 250},
    ]

    print("\n--- Running Test Predictions ---")
    for i, data in enumerate(test_cases, 1):
        test_df = pd.DataFrame([data], columns=feature_names)
        pred = model.predict(test_df)
        print(f"Test {i}: Predicted Power Output = {pred[0]:.2f} Watts")
        print(f"   - Input: Irradiance={data['irradiance']} W/m², Temp={data['temperature']}°C, Cloud={data['cloud_cover']}%, Area={data['surface_area']} m²")
        print("-" * 30)

if __name__ == "__main__":
    test_model()