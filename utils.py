import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from preprocess import WeatherPreprocessor

def load_models():
    models = {
        'preprocessor': WeatherPreprocessor(),
        'prev_scaler': joblib.load('models/prev_scaler.pkl'),
        'temp_model': joblib.load('models/temp_model.pkl'),
        'humidity_model': joblib.load('models/humidity_model.pkl'),
        'wind_model': joblib.load('models/wind_model.pkl'),
        'rain_model': joblib.load('models/rain_model.pkl'),
        'weather_model': joblib.load('models/weather_model.pkl')
    }
    models['preprocessor'].load('models/preprocessor.pkl')
    return models

def predict_weather(models, date_str, state, city, prev_temp, prev_humidity, prev_wind):
    # Prepare input DataFrame
    input_data = pd.DataFrame([{
        'date': date_str,
        'state': state,
        'city': city
    }])
    
    # Process basic features
    X_processed = models['preprocessor'].transform(input_data)
    
    # Process optional previous day features
    prev_features = pd.DataFrame([[prev_temp, prev_humidity, prev_wind]], columns=['prev_temp', 'prev_humidity', 'prev_wind'])
    prev_features_scaled = models['prev_scaler'].transform(prev_features)
    
    X_processed['prev_temp'] = prev_features_scaled[0, 0]
    X_processed['prev_humidity'] = prev_features_scaled[0, 1]
    X_processed['prev_wind'] = prev_features_scaled[0, 2]
    
    features = ['month', 'day', 'season', 'state_encoded', 'city_encoded', 'prev_temp', 'prev_humidity', 'prev_wind']
    X = X_processed[features]
    
    # Make Predictions
    temp_scaled_pred = models['temp_model'].predict(X)[0]
    hum_scaled_pred = models['humidity_model'].predict(X)[0]
    wind_scaled_pred = models['wind_model'].predict(X)[0]
    
    # Inverse transform predictions
    # Note: Preprocessor's scaler was trained on ['temperature', 'humidity', 'wind_speed']
    scaled_preds = np.array([[temp_scaled_pred, hum_scaled_pred, wind_scaled_pred]])
    raw_preds = models['preprocessor'].scaler.inverse_transform(scaled_preds)[0]
    
    temp_pred = raw_preds[0]
    hum_pred = raw_preds[1]
    wind_pred = raw_preds[2]
    
    rain_pred = models['rain_model'].predict(X)[0]
    weather_encoded_pred = models['weather_model'].predict(X)[0]
    
    # Decode weather
    weather_pred = models['preprocessor'].weather_encoder.inverse_transform([weather_encoded_pred])[0]
    
    return {
        'temperature': round(temp_pred, 1),
        'humidity': round(hum_pred, 1),
        'wind_speed': round(wind_pred, 1),
        'rain_prediction': 'Yes' if rain_pred == 1 else 'No',
        'weather_condition': weather_pred
    }

def get_locations():
    return {
        'Maharashtra': ['Mumbai', 'Pune', 'Nagpur'],
        'Gujarat': ['Ahmedabad', 'Surat', 'Vadodara'],
        'Karnataka': ['Bengaluru', 'Mysuru', 'Hubli'],
        'Delhi': ['New Delhi'],
        'Tamil Nadu': ['Chennai', 'Coimbatore', 'Madurai']
    }
