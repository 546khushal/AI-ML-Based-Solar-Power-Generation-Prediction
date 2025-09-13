# data_generator.py
import pandas as pd
import numpy as np
import random

def generate_solar_data(num_samples=20000):
    """
    Generates synthetic solar power generation data without using the pvlib library.
    
    This function creates a dataset by simulating solar radiation based on
    time of day, time of year, and randomized weather conditions.
    """
    np.random.seed(42)
    
    # Define a realistic location (Delhi) and system parameters
    lat, lon = 28.7041, 77.1025
    surface_tilt = 30
    surface_azimuth = 180
    
    # Generate data points over a year
    times = pd.date_range(start='2024-01-01', periods=num_samples, freq='30min')
    
    # Create features based on time and location
    hour_of_day = times.hour + times.minute / 60
    day_of_year = times.dayofyear
    
    # Simulate a diurnal (daily) and annual (yearly) solar cycle
    # Daily cycle: peak at noon, zero at night
    daily_irradiance = np.sin(np.pi * (hour_of_day - 6) / 12) * 1000
    
    # Annual cycle: higher in summer, lower in winter
    yearly_irradiance = 1 + np.cos(2 * np.pi * (day_of_year - 172) / 365) * 0.2
    
    # Base irradiance is the product of daily and yearly cycles
    base_irradiance = daily_irradiance * yearly_irradiance
    
    # Simulate weather and environmental factors
    temperatures = np.random.uniform(5, 45, num_samples)
    cloud_covers = np.random.uniform(0, 100, num_samples)
    
    # Apply randomness and weather effects
    cloud_factor = 1 - (cloud_covers / 100 * 0.7)  # More clouds = less sun
    noise = np.random.normal(0, 50, num_samples)
    
    irradiance = (base_irradiance * cloud_factor) + noise
    
    # Use clip on the NumPy array of irradiance values
    irradiance = np.clip(irradiance, a_min=0, a_max=None)
    
    # Simulate panel properties
    panel_efficiency = 0.20  # 20% efficiency
    area = np.random.uniform(1, 20, num_samples) # Panel area in m^2
    
    # Simple temperature model: higher irradiance means higher panel temp
    t_cell = temperatures + (irradiance / 800) * 25
    
    # Temperature correction factor
    temp_factor = (1 - 0.0045 * (t_cell - 25))
    
    # Final power calculation
    power = irradiance * area * panel_efficiency * temp_factor
    power = np.clip(power, a_min=0, a_max=None)
    
    df = pd.DataFrame({
        'irradiance': irradiance,
        'temperature': temperatures,
        'cloud_cover': cloud_covers,
        'surface_area': area,
        'efficiency': panel_efficiency,
        'tilt_angle': surface_tilt,
        'azimuth': surface_azimuth,
        'hour_of_day': hour_of_day,
        'day_of_year': day_of_year,
        'power_output': power
    })
    
    df.to_csv('solar_training_data.csv', index=False)
    print("Synthetic data generated and saved to solar_training_data.csv")
    return df

if __name__ == "__main__":
    generate_solar_data()