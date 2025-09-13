# database.py
import sqlite3
import pandas as pd
from datetime import datetime

DB_NAME = 'solar_predictions.db'

def init_db():
    """Initializes the SQLite database and creates the predictions table."""
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS predictions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  timestamp TEXT,
                  location TEXT,
                  irradiance REAL,
                  temperature REAL,
                  cloud_cover REAL,
                  surface_area REAL,
                  efficiency REAL,
                  tilt_angle REAL,
                  azimuth REAL,
                  prediction REAL)''')
    conn.commit()
    conn.close()
    print("Database initialized successfully.")

def save_prediction(input_data, prediction, location):
    """
    Saves a prediction and its input parameters to the database.
    This can be used for future model retraining.
    """
    try:
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        
        c.execute('''INSERT INTO predictions 
                     (timestamp, location, irradiance, temperature, cloud_cover, surface_area, efficiency, tilt_angle, azimuth, prediction)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                 (datetime.now().isoformat(), 
                  location,
                  input_data['irradiance'][0],
                  input_data['temperature'][0],
                  input_data['cloud_cover'][0],
                  input_data['surface_area'][0],
                  input_data['efficiency'][0],
                  input_data['tilt_angle'][0],
                  input_data['azimuth'][0],
                  prediction[0]))
        
        conn.commit()
        conn.close()
        print("Prediction saved to database.")
    except Exception as e:
        print(f"Error saving prediction to database: {e}")

if __name__ == "__main__":
    init_db()