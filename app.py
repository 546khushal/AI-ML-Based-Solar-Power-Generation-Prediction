# app.py
import streamlit as st
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os
import io

# Load environment variables first
from dotenv import load_dotenv
load_dotenv()

# Now import utils - after all other imports
try:
    from utils import get_historical_solar_data, calculate_optimal_angles, calculate_energy_savings, get_real_time_weather
except ImportError as e:
    st.error(f"Import Error: {e}")
    st.stop()

# Load trained model
try:
    model_data = joblib.load('solar_power_model.joblib')
    model = model_data['model']
    feature_names = model_data['feature_names']
except FileNotFoundError:
    st.error("❌ Model file not found. Please train the model first by running `python train_model.py`.")
    st.stop()
except Exception as e:
    st.error(f"❌ Error loading model: {e}")
    st.stop()

# --- Page Configuration and CSS ---
st.set_page_config(
    page_title="Solar Guru Pro", 
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF4B4B;
        text-align: center;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 1.2rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# --- Session State Initialization ---
if 'historical_data' not in st.session_state:
    st.session_state.historical_data = None
if 'current_city' not in st.session_state:
    st.session_state.current_city = "Delhi"
if 'last_update' not in st.session_state:
    st.session_state.last_update = datetime.now() - timedelta(minutes=15)
    
# --- Sidebar for Historical Data Analysis ---
with st.sidebar:
    st.header("📊 Historical Data Analysis")
    city = st.selectbox("Select City for Analysis", 
                        ["Delhi", "Mumbai", "Chennai", "Bangalore", "Kolkata", "Pune", "Hyderabad"],
                        index=0)
    
    days_back = st.slider("Analysis Period (days)", 7, 90, 30)
    
    if st.button("📈 Load Historical Data", use_container_width=True):
        st.session_state.historical_data = None  # Clear previous data
        st.session_state.current_city = city
        with st.spinner(f"Fetching {days_back} days of historical weather data for {city}..."):
            historical_data = get_historical_solar_data(city, days_back)
            if historical_data:
                st.session_state.historical_data = historical_data
                st.session_state.last_update = datetime.now()
                st.success(f"Loaded {days_back} days of historical data for {city}!")
            else:
                st.error("Could not fetch historical data. Please try again.")

    st.markdown("---")
    st.info("""
    **Data Source:** Open-Meteo Historical Weather API
    **Features:** Solar radiation, temperature, cloud cover
    **Period:** Up to 90 days of historical data
    """)

# --- Main App Content ---
st.markdown('<h1 class="main-header">☀️ Solar Guru Pro</h1>', unsafe_allow_html=True)
st.markdown("### Advanced Solar Power Prediction & Analysis Platform")

tab1, tab2, tab3 = st.tabs(["🚀 Live Prediction", "📈 Historical Analysis", "⚙️ System Configuration"])

# --- Tab 1: Live Prediction ---
with tab1:
    st.header("Live Solar Power Prediction")
    st.write("Enter your system details and get an instant power output estimate based on current weather conditions.")

    col_input, col_pred = st.columns([1, 1])
    
    with col_input:
        user_city = st.text_input("Enter your city or a nearby city", value="Delhi")
        surface_area = st.slider("Panel Surface Area (m²)", 1.0, 50.0, 10.0, 0.5)
        efficiency = st.slider("Panel Efficiency (%)", 15.0, 25.0, 21.0, 0.1) / 100

        with st.expander("Advanced Settings"):
            tilt_angle = st.slider("Panel Tilt Angle (°)", 0.0, 90.0, 30.0, 1.0)
            azimuth = st.slider("Azimuth Angle (°)", 0, 360, 180, 1) # 180 is South-facing

    if st.button("🔮 Predict Power Output", use_container_width=True):
        with st.spinner("Fetching current weather and predicting..."):
            weather_data = get_real_time_weather(user_city)
            if weather_data:
                # Prepare input data for the model
                input_data = {
                    'irradiance': [weather_data['irradiance']],
                    'temperature': [weather_data['temperature']],
                    'cloud_cover': [weather_data['cloud_cover']],
                    'surface_area': [surface_area],
                    'efficiency': [efficiency],
                    'tilt_angle': [tilt_angle],
                    'azimuth': [azimuth],
                    'hour_of_day': [datetime.now().hour],
                    'day_of_year': [datetime.now().timetuple().tm_yday]
                }
                
                input_df = pd.DataFrame(input_data, columns=feature_names)
                
                try:
                    prediction = model.predict(input_df)[0]
                    daily_energy = (prediction * 8) / 1000 # 8 hours of daylight
                    savings = calculate_energy_savings(daily_energy)
                    
                    with col_pred:
                        st.subheader(f"Results for {weather_data['city_name']}")
                        st.success(f"**Current Estimated Power Output:**")
                        st.metric("Power", f"{prediction:.2f} W", help="Watts")
                        st.metric("Daily Energy", f"{daily_energy:.2f} kWh", help="Kilowatt-hours per day (estimate)")
                        st.metric("Monthly Savings", f"₹{savings['monthly_savings']:.2f}", help="Estimated savings based on daily energy output")
                        
                        st.markdown("---")
                        st.write("Current Weather Conditions:")
                        st.info(f"""
                        **🌡️ Temp:** {weather_data['temperature']} °C
                        **☁️ Cloud Cover:** {weather_data['cloud_cover']}%
                        **☀️ Solar Irradiance:** {weather_data['irradiance']} W/m²
                        """)
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
            else:
                st.warning("Could not fetch current weather data. Please check the city name.")

# --- Tab 2: Historical Analysis ---
with tab2:
    st.header("Historical Solar Performance")
    if st.session_state.historical_data:
        data = st.session_state.historical_data
        df = pd.DataFrame(data['daily_data'])
        df['date'] = pd.to_datetime(df['date'])
        
        st.subheader(f"📅 Analysis for {data['city']} (Last {days_back} days)")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("🌡️ Avg Temp", f"{df['temperature'].mean():.1f}°C")
        with col2:
            st.metric("☀️ Avg Solar Rad", f"{df['solar_radiation'].mean():.1f} W/m²")
        with col3:
            st.metric("☁️ Avg Cloud", f"{df['cloud_cover'].mean():.1f}%")
        with col4:
            st.metric("🔥 Max Rad", f"{df['max_radiation'].max():.1f} W/m²")

        fig = px.line(df, x='date', y='solar_radiation', 
                      title='Daily Solar Radiation Trends',
                      labels={'solar_radiation': 'Solar Radiation (W/m²)', 'date': 'Date'})
        st.plotly_chart(fig, use_container_width=True)
        
        if st.checkbox("Show raw historical data"):
            st.dataframe(df)

        st.subheader("Actionable Insights & Recommendations")
        
        # Optimal angles recommendation
        optimal_tilt, optimal_azimuth = calculate_optimal_angles(data['latitude'])
        st.success(f"""
        **Optimal Panel Orientation for {data['city']}:**
        * **Tilt Angle:** {optimal_tilt:.1f}°
        * **Azimuth:** {optimal_azimuth}° (South-facing)
        
        Adjusting your panels to these angles can maximize energy capture year-round.
        """)
        
        # Downloadable Report
        st.markdown("---")
        st.subheader("Generate & Download Report")
        
        # Simulate predictions for the historical period using average user settings
        avg_irradiance = df['solar_radiation'].mean()
        avg_temp = df['temperature'].mean()
        avg_cloud = df['cloud_cover'].mean()
        
        # Create a DataFrame for predictions
        historical_pred_df = pd.DataFrame()
        historical_pred_df['date'] = df['date']
        
        # Using a fixed efficiency for the simulation
        fixed_efficiency = 0.21
        fixed_area = 10
        
        # Predict power for each historical day
        predictions = []
        for index, row in df.iterrows():
            input_data = {
                'irradiance': [row['solar_radiation']],
                'temperature': [row['temperature']],
                'cloud_cover': [row['cloud_cover']],
                'surface_area': [fixed_area],
                'efficiency': [fixed_efficiency],
                'tilt_angle': [optimal_tilt],
                'azimuth': [optimal_azimuth],
                'hour_of_day': [12],  # Assume noon for simplicity
                'day_of_year': [row['date'].timetuple().tm_yday]
            }
            input_df_pred = pd.DataFrame(input_data, columns=feature_names)
            pred = model.predict(input_df_pred)[0]
            predictions.append(pred)
            
        historical_pred_df['predicted_power_watts'] = predictions
        historical_pred_df['predicted_energy_kwh'] = historical_pred_df['predicted_power_watts'] * 8 / 1000

        # Create the report content
        report_content = io.StringIO()
        report_content.write(f"Solar Power Report for {data['city']}\n")
        report_content.write(f"Analysis Period: {df['date'].min().date()} to {df['date'].max().date()}\n\n")
        report_content.write("Key Metrics:\n")
        report_content.write(f"Average Daily Energy Generation: {historical_pred_df['predicted_energy_kwh'].mean():.2f} kWh\n")
        report_content.write(f"Total Predicted Energy: {historical_pred_df['predicted_energy_kwh'].sum():.2f} kWh\n")
        report_content.write("\nDaily Predicted Values:\n")
        historical_pred_df[['date', 'predicted_power_watts', 'predicted_energy_kwh']].to_csv(report_content, index=False)
        
        st.download_button(
            label="📄 Download Full Report (CSV)",
            data=report_content.getvalue(),
            file_name=f"solar_report_{data['city']}.csv",
            mime="text/csv",
            use_container_width=True
        )

    else:
        st.info("👈 Select a city and load historical data from the sidebar to begin analysis")
        st.image("https://images.unsplash.com/photo-1509391366360-2e959784a276?w=800", 
                 caption="Solar Energy Analysis", use_column_width=True)

# --- Tab 3: System Configuration ---
with tab3:
    st.header("System Calibration & Optimization")
    st.write("These settings help calibrate the platform for your specific solar panel system.")
    
    st.markdown("#### Model & Data Insights")
    st.info(f"""
    **Trained Model:** XGBoost Regressor
    **Training Data Size:** 20,000 samples (synthetic)
    **Core Features:** {', '.join(feature_names)}
    """)
    
    st.markdown("#### About the Model")
    st.write("""
    The model predicts solar power based on a variety of parameters. It's trained on a synthetic dataset 
    that simulates the physics of solar power generation, accounting for factors like solar radiation, 
    panel temperature, and cloud cover. This allows the model to learn complex, non-linear relationships 
    and provide accurate predictions even without large amounts of real-world historical data for your specific site.
    
    The platform is designed to be self-improving; with future updates, it can be retrained on real-time data to
    continuously enhance its prediction accuracy for your location.
    """)