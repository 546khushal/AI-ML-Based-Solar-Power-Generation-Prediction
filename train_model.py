# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import xgboost as xgb
import joblib
import os

def train_solar_model():
    """
    Trains and evaluates an XGBoost Regressor model on the solar power data.
    The model and feature names are saved for later use in the Streamlit app.
    """
    if not os.path.exists('solar_training_data.csv'):
        print("Data file not found. Please run data_generator.py first.")
        return
        
    df = pd.read_csv('solar_training_data.csv')
    
    # Features aur target separate karein
    X = df.drop('power_output', axis=1)
    y = df['power_output']
    
    # Feature names save karein
    feature_names = X.columns.tolist()
    print("Feature Names:", feature_names)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # XGBoost model banayein
    model = xgb.XGBRegressor(
        n_estimators=1000,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1  # Use all available cores
    )
    
    # Model train karein
    model.fit(X_train, y_train, 
              eval_set=[(X_test, y_test)],
              early_stopping_rounds=50,
              verbose=False)
    
    # Predictions aur evaluation
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Model Training Complete!")
    print(f"Mean Absolute Error: {mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Model aur feature names save karein
    model_data = {
        'model': model,
        'feature_names': feature_names
    }
    
    joblib.dump(model_data, 'solar_power_model.joblib')
    print("Model and feature names saved as solar_power_model.joblib")
    
    return model, feature_names

if __name__ == "__main__":
    train_solar_model()