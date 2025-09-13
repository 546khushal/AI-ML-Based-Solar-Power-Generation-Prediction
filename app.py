import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import numpy as np
import os
from dotenv import load_dotenv

# Load environment variables first
load_dotenv()

# Now import utils - after all other imports
try:
    from utils import get_historical_solar_data, calculate_optimal_angles, calculate_energy_savings
    from utils import get_city_coordinates, get_real_time_weather, estimate_irradiance_from_weather
    from utils import validate_numeric_dataframe
except ImportError as e:
    st.error(f"Import Error: {e}")
    st.stop()

# Load trained model
try:
    model_data = joblib.load('solar_power_model.joblib')
    model = model_data['model']
    feature_names = model_data['feature_names']
except FileNotFoundError:
    st.error("❌ Model file not found. Please train the model first.")
    st.stop()
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="Solar Guru Pro", 
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF4B4B;
        text-align: center;
        margin-bottom: 1rem;
    }
    .historical-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 15px;
        margin: 10px 0;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 12px;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
        margin: 10px 0;
        border-left: 4px solid #667eea;
    }
</style>
""", unsafe_allow_html=True)

# Main app
st.markdown('<h1 class="main-header">☀️ Solar Guru Pro</h1>', unsafe_allow_html=True)
st.markdown("### Advanced Solar Analysis with Historical Weather Data")

# Initialize session state
if 'historical_data' not in st.session_state:
    st.session_state.historical_data = None
if 'current_city' not in st.session_state:
    st.session_state.current_city = "Delhi"

# Sidebar for historical data analysis
with st.sidebar:
    st.header("📊 Historical Data Analysis")
    
    city = st.selectbox("Select City for Analysis", 
                       ["Delhi", "Mumbai", "Chennai", "Bangalore", "Kolkata", "Pune", "Hyderabad"],
                       index=0)
    
    days_back = st.slider("Analysis Period (days)", 7, 90, 30)
    
    if st.button("📈 Load Historical Data", use_container_width=True):
        with st.spinner("Fetching historical weather data from Open-Meteo..."):
            historical_data = get_historical_solar_data(city, days_back)
            if historical_data:
                st.session_state.historical_data = historical_data
                st.session_state.current_city = city
                st.success(f"Loaded {days_back} days of historical data for {city}!")
            else:
                st.error("Could not fetch historical data. Please try again.")

# Main content
if st.session_state.historical_data:
    data = st.session_state.historical_data
    st.markdown(f'<div class="historical-card"><h3>📅 Historical Analysis: {data["city"]}</h3></div>', unsafe_allow_html=True)
    
    # Convert to DataFrame for easier manipulation
    df = pd.DataFrame(data['daily_data'])
    df['date'] = pd.to_datetime(df['date'])
    
    # Display key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_temp = df['temperature'].mean()
        st.metric("🌡️ Avg Temperature", f"{avg_temp:.1f}°C")
    
    with col2:
        avg_radiation = df['solar_radiation'].mean()
        st.metric("☀️ Avg Solar Radiation", f"{avg_radiation:.1f} W/m²")
    
    with col3:
        avg_cloud = df['cloud_cover'].mean()
        st.metric("☁️ Avg Cloud Cover", f"{avg_cloud:.1f}%")
    
    with col4:
        max_radiation = df['max_radiation'].max()
        st.metric("🔥 Max Radiation", f"{max_radiation:.1f} W/m²")
    
    # Interactive charts
    st.subheader("📈 Historical Trends")
    
    tab1, tab2, tab3 = st.tabs(["Solar Radiation", "Weather Patterns", "Efficiency Analysis"])
    
    with tab1:
        fig = px.line(df, x='date', y='solar_radiation', 
                     title='Daily Solar Radiation Trends',
                     labels={'solar_radiation': 'Solar Radiation (W/m²)', 'date': 'Date'})
        st.plotly_chart(fig, use_container_width=True)
        
        # Radiation distribution
        fig_hist = px.histogram(df, x='solar_radiation', 
                               title='Distribution of Solar Radiation Values',
                               labels={'solar_radiation': 'Solar Radiation (W/m²)'})
        st.plotly_chart(fig_hist, use_container_width=True)
    
    with tab2:
        # Weather parameters
        fig_weather = go.Figure()
        fig_weather.add_trace(go.Scatter(x=df['date'], y=df['temperature'], 
                                       name='Temperature', line=dict(color='red')))
        fig_weather.add_trace(go.Scatter(x=df['date'], y=df['cloud_cover'], 
                                       name='Cloud Cover', yaxis='y2', line=dict(color='blue')))
        
        fig_weather.update_layout(
            title='Temperature and Cloud Cover Trends',
            yaxis=dict(title='Temperature (°C)', titlefont=dict(color='red')),
            yaxis2=dict(title='Cloud Cover (%)', titlefont=dict(color='blue'),
                       overlaying='y', side='right'),
            showlegend=True
        )
        st.plotly_chart(fig_weather, use_container_width=True)
    
    with tab3:
        # Calculate efficiency ratio
        df['clear_sky_radiation'] = df.apply(lambda row: 
            estimate_irradiance_from_weather(0, data['latitude'], data['longitude'], 
                                           row['date']), 
            axis=1
        )
        df['efficiency_ratio'] = df.apply(
            lambda row: min(row['solar_radiation'] / row['clear_sky_radiation'], 1.0) 
            if row['clear_sky_radiation'] > 0 else 0, 
            axis=1
        )
        
        fig_eff = px.line(df, x='date', y='efficiency_ratio',
                         title='Daily System Efficiency Ratio',
                         labels={'efficiency_ratio': 'Efficiency Ratio', 'date': 'Date'})
        st.plotly_chart(fig_eff, use_container_width=True)
        
        # Show efficiency statistics
        avg_efficiency = df['efficiency_ratio'].mean() * 100
        st.metric("📊 Average System Efficiency", f"{avg_efficiency:.1f}%")
    
    # Predictive analysis based on historical data
    st.subheader("🔮 Predictive Insights")
    
    # Calculate average conditions for prediction
    avg_irradiance = df['solar_radiation'].mean()
    avg_temp = df['temperature'].mean()
    avg_cloud = df['cloud_cover'].mean()
    
    # Sample panel configuration for prediction
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Sample Panel Configuration:**")
        surface_area = st.slider("Surface Area (m²)", 1.0, 20.0, 5.0, 0.5, key="hist_surface")
        efficiency_val = st.slider("Efficiency (%)", 15.0, 25.0, 18.0, 0.1, key="hist_efficiency") / 100
    
    with col2:
        tilt_angle, azimuth = calculate_optimal_angles(data['latitude'])
        st.write(f"**Optimal Angles for {data['city']}:**")
        st.write(f"Tilt Angle: {tilt_angle:.1f}°")
        st.write(f"Azimuth: {azimuth}° (South)")
    
    # Make prediction based on average conditions
    input_data = {
        'irradiance': [avg_irradiance],
        'temperature': [avg_temp],
        'cloud_cover': [avg_cloud],
        'surface_area': [surface_area],
        'efficiency': [efficiency_val],
        'tilt_angle': [tilt_angle],
        'azimuth': [azimuth]
    }
    
    input_df = pd.DataFrame(input_data, columns=feature_names)
    
    # Validate and ensure numeric data
    input_df = validate_numeric_dataframe(input_df, feature_names)
    
    try:
        prediction = model.predict(input_df)[0]
        daily_energy = (prediction * 10) / 1000  # 10 daylight hours assumption
        
        st.success(f"**Estimated Average Daily Output:** {prediction:.0f} Watts ({daily_energy:.2f} kWh)")
        
        # Show potential savings
        savings = calculate_energy_savings(daily_energy)
        st.metric("💰 Estimated Monthly Savings", f"₹{savings['monthly_savings']:.2f}")
        
    except Exception as e:
        st.error(f"Prediction error: {e}")
        st.info("Please check that all input values are valid numbers.")

else:
    st.info("👈 Select a city and load historical data from the sidebar to begin analysis")
    st.image("https://images.unsplash.com/photo-1509391366360-2e959784a276?w=800", 
             caption="Solar Energy Analysis", use_column_width=True)

# Footer
st.sidebar.markdown("---")
st.sidebar.info("""
**📊 Data Source:** Open-Meteo Historical Weather API
**📍 Features:** Historical solar radiation, temperature, cloud cover data
**⏰ Period:** Up to 90 days of historical data
**🌍 Coverage:** Global coverage with high accuracy
""")