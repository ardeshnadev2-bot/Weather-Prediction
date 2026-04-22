import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from utils import load_models, predict_weather, get_locations

# Set page configuration
st.set_page_config(page_title="Weather Prediction AI", page_icon="🌤️", layout="wide")

# Custom CSS for Premium Design
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .metric-card {
        background-color: #1e2530;
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        text-align: center;
        transition: transform 0.3s;
    }
    .metric-card:hover {
        transform: translateY(-5px);
    }
    .metric-title {
        font-size: 1.2rem;
        color: #a0aec0;
        margin-bottom: 10px;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: bold;
        color: #ffffff;
    }
    h1, h2, h3 {
        font-family: 'Inter', sans-serif;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_ml_models():
    return load_models()

try:
    models = get_ml_models()
except Exception as e:
    st.error("Failed to load models. Please ensure you have run the training script.")
    st.stop()

locations = get_locations()

# Sidebar
st.sidebar.title("🌍 Weather Prediction Settings")
st.sidebar.markdown("Configure parameters for the AI model.")

selected_state = st.sidebar.selectbox("Select State", list(locations.keys()))
selected_city = st.sidebar.selectbox("Select City", locations[selected_state])
target_date = st.sidebar.date_input("Select Date for Prediction", min_value=datetime.today())

st.sidebar.markdown("---")
st.sidebar.subheader("Previous Day Data (Optional)")
prev_temp = st.sidebar.slider("Previous Temperature (°C)", 10.0, 50.0, 25.0)
prev_humidity = st.sidebar.slider("Previous Humidity (%)", 0.0, 100.0, 60.0)
prev_wind = st.sidebar.slider("Previous Wind Speed (km/h)", 0.0, 50.0, 10.0)

# Main Title
st.title("🌤️ AI Weather Prediction Dashboard")
st.markdown(f"**Location:** {selected_city}, {selected_state} | **Date:** {target_date.strftime('%B %d, %Y')}")

if st.sidebar.button("Predict Weather", type="primary", use_container_width=True):
    with st.spinner("Analyzing atmospheric data..."):
        # Predict for the target date
        prediction = predict_weather(
            models, 
            target_date.strftime('%Y-%m-%d'), 
            selected_state, 
            selected_city, 
            prev_temp, 
            prev_humidity, 
            prev_wind
        )
        
        # Display KPI Cards
        st.markdown("### 📊 Today's Forecast")
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">🌡️ Temperature</div>
                <div class="metric-value">{prediction['temperature']}°C</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">💧 Humidity</div>
                <div class="metric-value">{prediction['humidity']}%</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">💨 Wind Speed</div>
                <div class="metric-value">{prediction['wind_speed']} km/h</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">🌧️ Rain</div>
                <div class="metric-value">{prediction['rain_prediction']}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col5:
            # Emoji based on condition
            condition = prediction['weather_condition']
            emoji = "☀️" if condition == 'Sunny' else "☁️" if condition == 'Cloudy' else "🌧️" if condition == 'Rainy' else "⛈️" if condition == 'Storm' else "🌤️"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">{emoji} Condition</div>
                <div class="metric-value" style="font-size:1.8rem; margin-top:10px;">{condition}</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("---")
        
        # 7-Day Forecast Generation
        st.markdown("### 📈 7-Day Forecast Trends")
        
        dates = [target_date + timedelta(days=i) for i in range(7)]
        forecast_data = []
        
        # To simulate a realistic forecast, we use the prediction as the new "previous" day
        curr_temp = prediction['temperature']
        curr_hum = prediction['humidity']
        curr_wind = prediction['wind_speed']
        
        for d in dates:
            pred = predict_weather(models, d.strftime('%Y-%m-%d'), selected_state, selected_city, curr_temp, curr_hum, curr_wind)
            forecast_data.append({
                'Date': d.strftime('%Y-%m-%d'),
                'Temperature': pred['temperature'],
                'Humidity': pred['humidity'],
                'Wind Speed': pred['wind_speed'],
                'Condition': pred['weather_condition']
            })
            curr_temp, curr_hum, curr_wind = pred['temperature'], pred['humidity'], pred['wind_speed']
            
        df_forecast = pd.DataFrame(forecast_data)
        
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            fig_temp = go.Figure()
            fig_temp.add_trace(go.Scatter(x=df_forecast['Date'], y=df_forecast['Temperature'],
                                mode='lines+markers',
                                name='Temperature',
                                line=dict(color='#ff7f0e', width=3),
                                marker=dict(size=8)))
            fig_temp.update_layout(title="Temperature Trend (°C)", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#fff'))
            st.plotly_chart(fig_temp, use_container_width=True)
            
        with col_chart2:
            fig_hum = go.Figure()
            fig_hum.add_trace(go.Bar(x=df_forecast['Date'], y=df_forecast['Humidity'],
                                name='Humidity',
                                marker_color='#1f77b4'))
            fig_hum.update_layout(title="Humidity Trend (%)", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#fff'))
            st.plotly_chart(fig_hum, use_container_width=True)
            
        st.markdown("### 🗺️ Location Map")
        # Approximate coordinates for Indian cities
        city_coords = {
            'Mumbai': [19.0760, 72.8777], 'Pune': [18.5204, 73.8567], 'Nagpur': [21.1458, 79.0882],
            'Ahmedabad': [23.0225, 72.5714], 'Surat': [21.1702, 72.8311], 'Vadodara': [22.3072, 73.1812],
            'Bengaluru': [12.9716, 77.5946], 'Mysuru': [12.2958, 76.6394], 'Hubli': [15.3647, 75.1240],
            'New Delhi': [28.6139, 77.2090],
            'Chennai': [13.0827, 80.2707], 'Coimbatore': [11.0168, 76.9558], 'Madurai': [9.9252, 78.1198]
        }
        
        if selected_city in city_coords:
            df_map = pd.DataFrame({
                'lat': [city_coords[selected_city][0]],
                'lon': [city_coords[selected_city][1]]
            })
            st.map(df_map, zoom=10, use_container_width=True)
        else:
            st.info("Map coordinates not available for this city.")
