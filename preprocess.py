import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import joblib
import os

def get_season(month):
    if month in [12, 1, 2]:
        return 0 # Winter
    elif month in [3, 4, 5]:
        return 1 # Summer
    elif month in [6, 7, 8, 9]:
        return 2 # Monsoon
    else:
        return 3 # Post-Monsoon

class WeatherPreprocessor:
    def __init__(self):
        self.state_encoder = LabelEncoder()
        self.city_encoder = LabelEncoder()
        self.weather_encoder = LabelEncoder()
        self.imputer = SimpleImputer(strategy='median')
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def fit_transform(self, df):
        df_processed = df.copy()
        
        # 1. Feature Engineering
        df_processed['date'] = pd.to_datetime(df_processed['date'])
        df_processed['month'] = df_processed['date'].dt.month
        df_processed['day'] = df_processed['date'].dt.day
        df_processed['season'] = df_processed['month'].apply(get_season)
        
        # 2. Handle missing values for numeric columns
        numeric_cols = ['temperature', 'humidity', 'wind_speed']
        df_processed[numeric_cols] = self.imputer.fit_transform(df_processed[numeric_cols])
        
        # 3. Label Encoding
        df_processed['state_encoded'] = self.state_encoder.fit_transform(df_processed['state'])
        df_processed['city_encoded'] = self.city_encoder.fit_transform(df_processed['city'])
        
        if 'weather_condition' in df_processed.columns:
            df_processed['weather_encoded'] = self.weather_encoder.fit_transform(df_processed['weather_condition'])
            
        # 4. Create rain target (Classification: Predict Rain Yes/No)
        if 'rainfall' in df_processed.columns:
            df_processed['rain_today'] = (df_processed['rainfall'] > 0).astype(int)
            
        # 5. Normalize numeric data
        df_processed[numeric_cols] = self.scaler.fit_transform(df_processed[numeric_cols])
        
        self.is_fitted = True
        return df_processed
        
    def transform(self, df):
        if not self.is_fitted:
            raise Exception("Preprocessor is not fitted yet.")
            
        df_processed = df.copy()
        
        # 1. Feature Engineering
        df_processed['date'] = pd.to_datetime(df_processed['date'])
        df_processed['month'] = df_processed['date'].dt.month
        df_processed['day'] = df_processed['date'].dt.day
        df_processed['season'] = df_processed['month'].apply(get_season)
        
        # 2. Handle missing values
        numeric_cols = ['temperature', 'humidity', 'wind_speed']
        
        # Handle cases where columns might be missing during inference
        cols_to_impute = [c for c in numeric_cols if c in df_processed.columns]
        
        # We need all numeric columns to apply scaling properly, so add dummy ones if missing
        for col in numeric_cols:
            if col not in df_processed.columns:
                df_processed[col] = 0 # Default before transform
                
        df_processed[numeric_cols] = self.imputer.transform(df_processed[numeric_cols])
        
        # 3. Label Encoding
        # Handle unseen labels by assigning a default or skipping if it's single row
        df_processed['state_encoded'] = df_processed['state'].apply(
            lambda x: self.state_encoder.transform([x])[0] if x in self.state_encoder.classes_ else -1
        )
        df_processed['city_encoded'] = df_processed['city'].apply(
            lambda x: self.city_encoder.transform([x])[0] if x in self.city_encoder.classes_ else -1
        )
        
        # 5. Normalize numeric data
        df_processed[numeric_cols] = self.scaler.transform(df_processed[numeric_cols])
        
        return df_processed

    def save(self, filepath):
        joblib.dump({
            'state_encoder': self.state_encoder,
            'city_encoder': self.city_encoder,
            'weather_encoder': self.weather_encoder,
            'imputer': self.imputer,
            'scaler': self.scaler
        }, filepath)
        
    def load(self, filepath):
        data = joblib.load(filepath)
        self.state_encoder = data['state_encoder']
        self.city_encoder = data['city_encoder']
        self.weather_encoder = data['weather_encoder']
        self.imputer = data['imputer']
        self.scaler = data['scaler']
        self.is_fitted = True
