
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler  # <-- Import MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib
import os

def generate_synthetic_data():
    """Generates a synthetic dataset for pollution source classification."""
    np.random.seed(42)
    n_samples = 1000
    
    # Define features for different pollution sources
    # Traffic: High NO2, moderate PM2.5
    traffic = pd.DataFrame({
        'no2': np.random.normal(loc=80, scale=15, size=n_samples),
        'so2': np.random.normal(loc=10, scale=5, size=n_samples),
        'pm25': np.random.normal(loc=60, scale=20, size=n_samples),
        'co': np.random.normal(loc=1.5, scale=0.5, size=n_samples),
        'o3': np.random.normal(loc=30, scale=10, size=n_samples),
        'pm10': np.random.normal(loc=90, scale=25, size=n_samples),
        'source': 'Traffic'
    })

    # Industrial: High SO2, high PM10
    industrial = pd.DataFrame({
        'no2': np.random.normal(loc=30, scale=10, size=n_samples),
        'so2': np.random.normal(loc=90, scale=20, size=n_samples),
        'pm25': np.random.normal(loc=70, scale=25, size=n_samples),
        'co': np.random.normal(loc=0.8, scale=0.4, size=n_samples),
        'o3': np.random.normal(loc=40, scale=12, size=n_samples),
        'pm10': np.random.normal(loc=120, scale=30, size=n_samples),
        'source': 'Industrial'
    })

    # Biomass Burning: High PM2.5, high CO
    biomass = pd.DataFrame({
        'no2': np.random.normal(loc=20, scale=8, size=n_samples),
        'so2': np.random.normal(loc=15, scale=7, size=n_samples),
        'pm25': np.random.normal(loc=150, scale=40, size=n_samples),
        'co': np.random.normal(loc=2.5, scale=0.8, size=n_samples),
        'o3': np.random.normal(loc=25, scale=8, size=n_samples),
        'pm10': np.random.normal(loc=180, scale=50, size=n_samples),
        'source': 'Biomass Burning'
    })
    
    # Mixed: Moderate levels of everything
    mixed = pd.DataFrame({
        'no2': np.random.normal(loc=45, scale=10, size=n_samples),
        'so2': np.random.normal(loc=40, scale=10, size=n_samples),
        'pm25': np.random.normal(loc=50, scale=15, size=n_samples),
        'co': np.random.normal(loc=1.0, scale=0.3, size=n_samples),
        'o3': np.random.normal(loc=50, scale=15, size=n_samples),
        'pm10': np.random.normal(loc=60, scale=20, size=n_samples),
        'source': 'Mixed'
    })

    df = pd.concat([traffic, industrial, biomass, mixed], ignore_index=True)
    
    # Ensure no negative values
    for col in ['no2', 'so2', 'pm25', 'co', 'o3', 'pm10']:
        df[col] = df[col].clip(lower=0)
        
    return df

def train_and_save_model():
    """
    Trains a classifier with robust Min-Max data normalization and saves the pipeline.
    """
    df = generate_synthetic_data()
    
    features = ['no2', 'so2', 'pm25', 'co', 'o3', 'pm10']
    target = 'source'
    
    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # --- ROBUST NORMALIZATION AND MODEL PIPELINE ---
    # Using MinMaxScaler to scale features to a 0-1 range. This is more effective
    # for features with very different scales, like in our pollution data.
    pipeline = Pipeline([
        ('scaler', MinMaxScaler()),  # <-- Use MinMaxScaler instead of StandardScaler
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    
    # Train the entire pipeline
    pipeline.fit(X_train, y_train)
    
    print("--- Model Evaluation with Min-Max Normalized Data ---")
    y_pred = pipeline.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    # --- PATH CORRECTION ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, "pollution_classifier.joblib")

    # Save the entire pipeline (scaler + classifier)
    joblib.dump(pipeline, output_path)
    print(f"\nModel pipeline (MinMaxScaler + classifier) successfully trained and saved to: {output_path}")

if __name__ == '__main__':
    train_and_save_model()
