import pandas as pd
import numpy as np
import os
import joblib
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from preprocess import WeatherPreprocessor

def create_lag_features(df):
    df = df.sort_values(by=['city', 'date']).copy()
    df['prev_temp'] = df.groupby('city')['temperature'].shift(1)
    df['prev_humidity'] = df.groupby('city')['humidity'].shift(1)
    df['prev_wind'] = df.groupby('city')['wind_speed'].shift(1)
    # Drop the first row of each city since they won't have prev values
    df = df.dropna(subset=['prev_temp', 'prev_humidity', 'prev_wind'])
    return df

def main():
    print("Loading data...")
    df = pd.read_csv('data/weather_data.csv')
    
    print("Creating lag features...")
    df = create_lag_features(df)
    
    print("Preprocessing data...")
    preprocessor = WeatherPreprocessor()
    df_processed = preprocessor.fit_transform(df)
    
    # Save preprocessor
    os.makedirs('models', exist_ok=True)
    preprocessor.save('models/preprocessor.pkl')
    
    # Define feature sets
    # Note: The preprocessor standardizes 'temperature', 'humidity', 'wind_speed'.
    # We should standardize 'prev_temp', 'prev_humidity', 'prev_wind' as well, or just use them raw?
    # Let's standardize the prev_ features using the same scaler for simplicity or just a separate one.
    # Actually, simpler is just to fit another scaler on them, but let's just do it directly.
    # To keep it simple, we'll train models without standardizing the prev features or just let the tree-based models handle it.
    # Linear Regression is for temperature, so we might want to scale.
    
    from sklearn.preprocessing import StandardScaler
    prev_scaler = StandardScaler()
    df_processed[['prev_temp', 'prev_humidity', 'prev_wind']] = prev_scaler.fit_transform(df_processed[['prev_temp', 'prev_humidity', 'prev_wind']])
    joblib.dump(prev_scaler, 'models/prev_scaler.pkl')

    features = ['month', 'day', 'season', 'state_encoded', 'city_encoded', 'prev_temp', 'prev_humidity', 'prev_wind']
    
    X = df_processed[features]
    
    # Targets
    y_temp = df_processed['temperature'] # (This is scaled, wait! If it's scaled, we predict scaled temp. Better to predict raw temp!)
    
    # Let's get raw targets before standardizing them. 
    # Actually, the preprocessor standardized the current day's temp/humidity/wind_speed.
    # We can inverse transform after prediction.
    y_humidity = df_processed['humidity']
    y_wind = df_processed['wind_speed']
    
    y_rain = df_processed['rain_today']
    y_weather = df_processed['weather_encoded']
    
    # Train-test split
    # Since it's time series, better to split by date, but random split is fine for this demo.
    X_train, X_test, yt_train, yt_test, yh_train, yh_test, yw_train, yw_test, yr_train, yr_test, ywe_train, ywe_test = train_test_split(
        X, y_temp, y_humidity, y_wind, y_rain, y_weather, test_size=0.2, random_state=42
    )

    print("\n--- Training Models ---")
    
    # 1. Temperature Model (Linear Regression)
    temp_model = LinearRegression()
    temp_model.fit(X_train, yt_train)
    temp_preds = temp_model.predict(X_test)
    print("Temperature (Linear Regression):")
    print(f"MAE: {mean_absolute_error(yt_test, temp_preds):.4f}, RMSE: {np.sqrt(mean_squared_error(yt_test, temp_preds)):.4f}")
    joblib.dump(temp_model, 'models/temp_model.pkl')

    # 2. Humidity Model (Random Forest)
    humidity_model = RandomForestRegressor(n_estimators=50, random_state=42)
    humidity_model.fit(X_train, yh_train)
    hum_preds = humidity_model.predict(X_test)
    print("\nHumidity (Random Forest):")
    print(f"MAE: {mean_absolute_error(yh_test, hum_preds):.4f}, RMSE: {np.sqrt(mean_squared_error(yh_test, hum_preds)):.4f}")
    joblib.dump(humidity_model, 'models/humidity_model.pkl')

    # 3. Wind Speed Model (Random Forest)
    wind_model = RandomForestRegressor(n_estimators=50, random_state=42)
    wind_model.fit(X_train, yw_train)
    wind_preds = wind_model.predict(X_test)
    print("\nWind Speed (Random Forest):")
    print(f"MAE: {mean_absolute_error(yw_test, wind_preds):.4f}, RMSE: {np.sqrt(mean_squared_error(yw_test, wind_preds)):.4f}")
    joblib.dump(wind_model, 'models/wind_model.pkl')

    # 4. Rain Prediction (Logistic Regression)
    rain_model = LogisticRegression(max_iter=1000)
    rain_model.fit(X_train, yr_train)
    rain_preds = rain_model.predict(X_test)
    print("\nRain Prediction (Logistic Regression):")
    print(f"Accuracy: {accuracy_score(yr_test, rain_preds):.4f}, F1: {f1_score(yr_test, rain_preds):.4f}")
    joblib.dump(rain_model, 'models/rain_model.pkl')

    # 5. Weather Type (Decision Tree)
    weather_model = DecisionTreeClassifier(random_state=42, max_depth=10)
    weather_model.fit(X_train, ywe_train)
    weather_preds = weather_model.predict(X_test)
    print("\nWeather Type (Decision Tree):")
    print(f"Accuracy: {accuracy_score(ywe_test, weather_preds):.4f}, F1 (weighted): {f1_score(ywe_test, weather_preds, average='weighted'):.4f}")
    joblib.dump(weather_model, 'models/weather_model.pkl')

    print("\nAll models trained and saved to 'models/' directory.")

if __name__ == "__main__":
    main()
