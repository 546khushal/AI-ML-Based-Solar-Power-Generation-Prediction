# utils.py
import pandas as pd
import numpy as np
import requests
from geopy.geocoders import Nominatim
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv

load_dotenv()

# --- Core Utility Functions ---

def calculate_optimal_angles(latitude):
    """
    Calculates optimal tilt and azimuth angles for a given latitude.
    A simplified heuristic for year-round optimization.
    """
    optimal_tilt = np.abs(latitude) * 0.87  # A common rule of thumb
    if latitude >= 0:
        optimal_azimuth = 180  # South-facing for Northern Hemisphere
    else:
        optimal_azimuth = 0    # North-facing for Southern Hemisphere
    
    return optimal_tilt, optimal_azimuth

def calculate_energy_savings(daily_energy_kwh, electricity_rate=8.0):
    """
    Calculates monthly and yearly savings based on daily energy output.
    Assumes an average electricity rate in INR (₹).
    """
    monthly_energy = daily_energy_kwh * 30.4  # Average days per month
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

def get_city_coordinates(city_name):
    """
    Get latitude and longitude for a city name.
    Prioritizes Open-Meteo Geocoding API, with Nominatim as a fallback.
    """
    try:
        geocoding_url = "https://geocoding-api.open-meteo.com/v1/search"
        params = {'name': city_name, 'count': 1, 'language': 'en', 'format': 'json'}
        response = requests.get(geocoding_url, params=params, timeout=10)
        data = response.json()
        
        if 'results' in data and len(data['results']) > 0:
            location = data['results'][0]
            return location['latitude'], location['longitude'], location.get('name', city_name)
        else:
            geolocator = Nominatim(user_agent="solar_guru_app")
            location = geolocator.geocode(city_name)
            if location:
                return location.latitude, location.longitude, city_name
            else:
                return None, None, city_name
    except Exception as e:
        print(f"Error fetching coordinates: {e}")
        return None, None, city_name

# --- Data Sourcing Functions ---

def get_historical_solar_data(city_name, days_back=30):
    """
    Fetches historical weather data from Open-Meteo for a given city and
    aggregates it into daily averages.
    """
    lat, lon, city_name = get_city_coordinates(city_name)
    if not lat or not lon:
        return None
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days_back)
    
    try:
        url = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            'latitude': lat,
            'longitude': lon,
            'start_date': start_date.strftime('%Y-%m-%d'),
            'end_date': end_date.strftime('%Y-%m-%d'),
            'hourly': 'temperature_2m,relative_humidity_2m,cloud_cover,shortwave_radiation,wind_speed_10m',
            'timezone': 'auto'
        }
        
        response = requests.get(url, params=params, timeout=15)
        data = response.json()
        
        if 'hourly' not in data:
            return None
        
        df = pd.DataFrame(data['hourly'])
        df['time'] = pd.to_datetime(df['time'])
        df['date'] = df['time'].dt.date
        df['hour'] = df['time'].dt.hour
        
        # Aggregate hourly data to daily averages
        daily_df = df.groupby('date').agg(
            temperature=('temperature_2m', 'mean'),
            humidity=('relative_humidity_2m', 'mean'),
            cloud_cover=('cloud_cover', 'mean'),
            solar_radiation=('shortwave_radiation', 'mean'),
            max_radiation=('shortwave_radiation', 'max'),
            wind_speed=('wind_speed_10m', 'mean')
        ).reset_index()
        
        return {
            'city': city_name,
            'latitude': lat,
            'longitude': lon,
            'daily_data': daily_df.to_dict('records')
        }
        
    except Exception as e:
        print(f"Error fetching historical data: {e}")
        return None

def get_real_time_weather(city_name):
    """
    Get real-time weather data (current hour) using Open-Meteo API.
    """
    lat, lon, city_name = get_city_coordinates(city_name)
    if not lat or not lon:
        return None
    
    try:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            'latitude': lat,
            'longitude': lon,
            'current': 'temperature_2m,relative_humidity_2m,cloud_cover,wind_speed_10m,is_day',
            'hourly': 'shortwave_radiation',
            'timezone': 'auto'
        }
        
        response = requests.get(url, params=params, timeout=10)
        data = response.json()
        
        if 'current' not in data or not data['current']['is_day']:
            # No solar output at night
            return None
            
        current = data['current']
        
        # Find the most recent hourly solar radiation value
        hourly_df = pd.DataFrame(data['hourly'])
        hourly_df['time'] = pd.to_datetime(hourly_df['time'])
        current_time_utc = datetime.utcnow()
        closest_hour = hourly_df.iloc[(hourly_df['time'] - current_time_utc).abs().argsort()[:1]]
        
        irradiance = closest_hour['shortwave_radiation'].values[0] if not closest_hour.empty else 0
        
        return {
            'temperature': current['temperature_2m'],
            'humidity': current['relative_humidity_2m'],
            'cloud_cover': current['cloud_cover'],
            'irradiance': irradiance,
            'wind_speed': current['wind_speed_10m'],
            'city_name': city_name,
            'latitude': lat,
            'longitude': lon
        }
    except Exception as e:
        print(f"Error fetching real-time weather: {e}")
        return None