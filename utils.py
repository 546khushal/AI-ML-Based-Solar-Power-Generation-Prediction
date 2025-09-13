import pandas as pd
import numpy as np
import requests
from geopy.geocoders import Nominatim
from datetime import datetime, timedelta
import os
import json
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Create data directory if it doesn't exist
os.makedirs('data', exist_ok=True)

def save_to_json(data, filename):
    """
    Save data to JSON file with pretty formatting
    """
    try:
        filepath = os.path.join('data', filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False, default=str)
        return True
    except Exception as e:
        print(f"Error saving to JSON: {e}")
        return False

def load_from_json(filename):
    """
    Load data from JSON file
    """
    try:
        filepath = os.path.join('data', filename)
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None
    except Exception as e:
        print(f"Error loading from JSON: {e}")
        return None

def calculate_optimal_angles(latitude):
    """
    Calculate optimal tilt and azimuth angles
    """
    optimal_tilt = max(0, min(45, latitude * 0.9))
    optimal_azimuth = 180  # South facing
    return optimal_tilt, optimal_azimuth

def estimate_daily_energy(power_watts, daylight_hours=8):
    """
    Convert power to daily energy output
    """
    return (power_watts * daylight_hours) / 1000  # kWh

def get_city_coordinates(city_name):
    """
    Get latitude and longitude for a city name using Open-Meteo Geocoding API
    """
    try:
        geocoding_url = "https://geocoding-api.open-meteo.com/v1/search"
        params = {
            'name': city_name,
            'count': 1,
            'language': 'en',
            'format': 'json'
        }
        
        response = requests.get(geocoding_url, params=params, timeout=10)
        data = response.json()
        
        # Save API response to JSON
        save_to_json(data, f'geocoding_{city_name.lower()}.json')
        
        if 'results' in data and len(data['results']) > 0:
            location = data['results'][0]
            return location['latitude'], location['longitude'], location.get('name', city_name)
        else:
            # Fallback to Nominatim
            geolocator = Nominatim(user_agent="solar_guru_app")
            location = geolocator.geocode(city_name)
            if location:
                return location.latitude, location.longitude, city_name
            else:
                return None, None, city_name
    except Exception as e:
        print(f"Error getting coordinates: {e}")
        return None, None, city_name

def get_historical_weather_openmeteo(lat, lon, start_date, end_date, city_name):
    """
    Get historical weather data from Open-Meteo API and save to JSON
    """
    try:
        url = "https://archive-api.open-meteo.com/v1/archive"
        
        params = {
            'latitude': lat,
            'longitude': lon,
            'start_date': start_date.strftime('%Y-%m-%d'),
            'end_date': end_date.strftime('%Y-%m-%d'),
            'hourly': 'temperature_2m,relative_humidity_2m,cloud_cover,shortwave_radiation,wind_speed_10m',
            'timezone': 'auto',
            'models': 'best_match'
        }
        
        response = requests.get(url, params=params, timeout=15)
        data = response.json()
        
        # Save full API response to JSON
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_to_json(data, f'historical_{city_name.lower()}_{timestamp}.json')
        save_to_json(data, f'historical_{city_name.lower()}_latest.json')
        
        if 'hourly' in data:
            return data['hourly']
        else:
            return None
            
    except Exception as e:
        print(f"Error fetching historical data: {e}")
        return None

def safe_float_conversion(value, default=0.0):
    """
    Safely convert value to float, handling None and other invalid types
    """
    if value is None:
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default

def get_historical_solar_data(city_name, days_back=30):
    """
    Get historical solar and weather data for a city and save processed data to JSON
    """
    lat, lon, city_name = get_city_coordinates(city_name)
    if not lat or not lon:
        print(f"Could not get coordinates for {city_name}. Using default location (Delhi).")
        lat, lon = 28.6139, 77.2090  # Default to Delhi coordinates
        city_name = "Delhi"
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days_back)
    
    hourly_data = get_historical_weather_openmeteo(lat, lon, start_date, end_date, city_name)
    
    # Save metadata about the request
    metadata = {
        'city': city_name,
        'latitude': lat,
        'longitude': lon,
        'start_date': start_date.strftime('%Y-%m-%d'),
        'end_date': end_date.strftime('%Y-%m-%d'),
        'days_back': days_back,
        'fetch_time': datetime.now().isoformat(),
        'data_source': 'Open-Meteo API' if hourly_data else 'Demo Data'
    }
    
    if not hourly_data:
        print("Could not fetch data from Open-Meteo API. Using demo data.")
        result = generate_demo_data(city_name, lat, lon, days_back)
    else:
        # Process hourly data into daily averages
        times = hourly_data['time']
        temperatures = hourly_data['temperature_2m']
        humidities = hourly_data['relative_humidity_2m']
        cloud_covers = hourly_data['cloud_cover']
        radiations = hourly_data.get('shortwave_radiation', [0] * len(times))
        wind_speeds = hourly_data['wind_speed_10m']
        
        daily_data = []
        current_date = None
        daily_values = {'temp': [], 'humidity': [], 'cloud': [], 'radiation': [], 'wind': []}
        
        for i, time_str in enumerate(times):
            time_obj = datetime.fromisoformat(time_str.replace('Z', '+00:00'))
            date_str = time_obj.strftime('%Y-%m-%d')
            
            if current_date != date_str:
                if current_date and daily_values['temp']:
                    # Calculate daily averages - ensure numeric values
                    daily_data.append({
                        'date': current_date,
                        'temperature': float(np.nanmean(daily_values['temp'])),
                        'humidity': float(np.nanmean(daily_values['humidity'])),
                        'cloud_cover': float(np.nanmean(daily_values['cloud'])),
                        'solar_radiation': float(np.nanmean(daily_values['radiation'])),
                        'wind_speed': float(np.nanmean(daily_values['wind'])),
                        'max_radiation': float(np.nanmax(daily_values['radiation'])) if daily_values['radiation'] else 0.0
                    })
                
                current_date = date_str
                daily_values = {'temp': [], 'humidity': [], 'cloud': [], 'radiation': [], 'wind': []}
            
            # Safely convert all values to float, handling None values
            daily_values['temp'].append(safe_float_conversion(temperatures[i], 25.0))
            daily_values['humidity'].append(safe_float_conversion(humidities[i], 50.0))
            daily_values['cloud'].append(safe_float_conversion(cloud_covers[i], 30.0))
            daily_values['radiation'].append(safe_float_conversion(radiations[i], 500.0))
            daily_values['wind'].append(safe_float_conversion(wind_speeds[i], 2.0))
        
        # Add the last day
        if current_date and daily_values['temp']:
            daily_data.append({
                'date': current_date,
                'temperature': float(np.nanmean(daily_values['temp'])),
                'humidity': float(np.nanmean(daily_values['humidity'])),
                'cloud_cover': float(np.nanmean(daily_values['cloud'])),
                'solar_radiation': float(np.nanmean(daily_values['radiation'])),
                'wind_speed': float(np.nanmean(daily_values['wind'])),
                'max_radiation': float(np.nanmax(daily_values['radiation'])) if daily_values['radiation'] else 0.0
            })
        
        result = {
            'city': city_name,
            'latitude': lat,
            'longitude': lon,
            'daily_data': daily_data
        }
    
    # Add metadata to result
    result['metadata'] = metadata
    
    # Save processed data to JSON
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_to_json(result, f'processed_{city_name.lower()}_{timestamp}.json')
    save_to_json(result, f'processed_{city_name.lower()}_latest.json')
    
    return result

def generate_demo_data(city_name, lat, lon, days_back=30):
    """
    Generate demo data when API is not available
    """
    daily_data = []
    base_date = datetime.now() - timedelta(days=days_back)
    
    for i in range(days_back):
        current_date = (base_date + timedelta(days=i)).strftime('%Y-%m-%d')
        
        # Generate realistic demo data with some randomness
        temperature = 20 + 10 * np.sin(i/7) + np.random.normal(0, 2)
        humidity = 50 + 20 * np.sin(i/5) + np.random.normal(0, 5)
        cloud_cover = 30 + 40 * np.random.random()
        solar_radiation = 400 + 300 * np.sin(i/7) * (1 - cloud_cover/100) + np.random.normal(0, 50)
        wind_speed = 2 + 3 * np.random.random()
        
        daily_data.append({
            'date': current_date,
            'temperature': max(10, min(40, temperature)),
            'humidity': max(20, min(90, humidity)),
            'cloud_cover': max(0, min(100, cloud_cover)),
            'solar_radiation': max(100, min(1000, solar_radiation)),
            'wind_speed': max(0, min(15, wind_speed)),
            'max_radiation': max(100, min(1000, solar_radiation * 1.2))
        })
    
    return {
        'city': city_name,
        'latitude': lat,
        'longitude': lon,
        'daily_data': daily_data
    }

def calculate_energy_savings(daily_energy_kwh, electricity_rate=8.0):
    """
    Calculate monthly and yearly savings
    """
    monthly_energy = daily_energy_kwh * 30
    yearly_energy = daily_energy_kwh * 365
    
    monthly_savings = monthly_energy * electricity_rate
    yearly_savings = yearly_energy * electricity_rate
    
    return {
        'daily_energy': daily_energy_kwh,
        'monthly_energy': monthly_energy,
        'yearly_energy': yearly_energy,
        'daily_savings': daily_energy_kwh * electricity_rate,
        'monthly_savings': monthly_savings,
        'yearly_savings': yearly_savings
    }

def estimate_irradiance_from_weather(cloud_cover, latitude, longitude, date=None):
    """
    Estimate solar irradiance based on cloud cover and location
    """
    if date is None:
        date = datetime.now()
    
    # Clear sky irradiance estimation
    day_of_year = date.timetuple().tm_yday
    lat_rad = np.radians(latitude)
    
    # Solar declination (simplified)
    declination = 23.45 * np.sin(np.radians(360 * (284 + day_of_year) / 365))
    
    # Solar noon altitude
    hour_angle = 0
    altitude = np.arcsin(
        np.sin(lat_rad) * np.sin(np.radians(declination)) +
        np.cos(lat_rad) * np.cos(np.radians(declination)) * np.cos(np.radians(hour_angle))
    )
    
    # Maximum possible irradiance
    max_irradiance = 1000 * max(0, np.sin(altitude))
    
    # Adjust for cloud cover
    cloud_factor = 1 - (cloud_cover / 100 * 0.7)
    estimated_irradiance = max_irradiance * cloud_factor
    
    return min(max(estimated_irradiance, 0), 1000)

def get_real_time_weather(city_name):
    """
    Get real-time weather data using Open-Meteo API
    """
    lat, lon, city_name = get_city_coordinates(city_name)
    if not lat or not lon:
        return None
    
    try:
        url = "https://api.open-meteo.com/v1/forecast"
        
        params = {
            'latitude': lat,
            'longitude': lon,
            'current': 'temperature_2m,relative_humidity_2m,cloud_cover,wind_speed_10m',
            'timezone': 'auto'
        }
        
        response = requests.get(url, params=params, timeout=10)
        data = response.json()
        
        if 'current' in data:
            current = data['current']
            return {
                'temperature': safe_float_conversion(current['temperature_2m'], 25.0),
                'humidity': safe_float_conversion(current['relative_humidity_2m'], 50.0),
                'cloud_cover': safe_float_conversion(current['cloud_cover'], 30.0),
                'wind_speed': safe_float_conversion(current['wind_speed_10m'], 2.0),
                'city_name': city_name,
                'latitude': lat,
                'longitude': lon
            }
        else:
            return None
            
    except Exception as e:
        print(f"Error fetching real-time weather: {e}")
        return None

def validate_numeric_dataframe(df, feature_names):
    """
    Ensure DataFrame contains only numeric values for model prediction
    """
    # Convert all columns to numeric, coercing errors to NaN
    for col in feature_names:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Fill any NaN values with appropriate defaults
    defaults = {
        'irradiance': 500.0,
        'temperature': 25.0,
        'cloud_cover': 30.0,
        'surface_area': 5.0,
        'efficiency': 0.18,
        'tilt_angle': 30.0,
        'azimuth': 180.0
    }
    
    for col in df.columns:
        if col in defaults and df[col].isna().any():
            df[col] = df[col].fillna(defaults[col])
        else:
            df[col] = df[col].fillna(0)
    
    return df