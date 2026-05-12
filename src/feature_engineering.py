import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from pathlib import Path
import joblib

DATA_PATH = Path(__file__).parent.parent / 'data' / 'shipments.csv'
OUTPUT_PATH = Path(__file__).parent.parent / 'data' / 'features.csv'
SCALER_PATH = Path(__file__).parent.parent / 'outputs' / 'scaler.pkl'
ENCODER_PATH = Path(__file__).parent.parent / 'outputs' / 'encoders.pkl'

def build_features(df: pd.DataFrame, fit: bool = True):
    df = df.copy()

    # Distance buckets
    df['distance_bucket'] = pd.cut(df['distance_km'],
        bins=[0, 500, 1000, 2000, 3000],
        labels=['short', 'medium', 'long', 'very_long'])

    # Weight buckets
    df['weight_bucket'] = pd.cut(df['weight_kg'],
        bins=[0, 10, 30, 60, np.inf],
        labels=['light', 'medium', 'heavy', 'very_heavy'])

    # Weather risk score
    weather_risk = {'Clear': 0, 'Rain': 1, 'Fog': 2, 'Snow': 3, 'Storm': 4}
    df['weather_risk_score'] = df['weather_condition'].map(weather_risk)

    # Shipment priority score
    priority = {'Overnight': 3, 'Express': 2, 'Standard': 1, 'Economy': 0}
    df['priority_score'] = df['shipment_type'].map(priority)

    # Interaction features
    df['distance_x_stops'] = df['distance_km'] * df['num_stops']
    df['risk_score'] = (
        df['weather_risk_score'] * 0.3 +
        (1 - df['historical_ontime_rate']) * 0.5 +
        (df['distance_km'] / 3000) * 0.2
    )

    cat_cols = ['carrier', 'origin', 'destination', 'distance_bucket', 'weight_bucket']
    encoders = {}

    if fit:
        for col in cat_cols:
            le = LabelEncoder()
            df[col + '_enc'] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        joblib.dump(encoders, ENCODER_PATH)
    else:
        encoders = joblib.load(ENCODER_PATH)
        for col in cat_cols:
            df[col + '_enc'] = encoders[col].transform(df[col].astype(str))

    feature_cols = [
        'distance_km', 'weight_kg', 'num_stops', 'historical_ontime_rate',
        'weather_risk_score', 'priority_score', 'distance_x_stops', 'risk_score',
        'carrier_enc', 'origin_enc', 'destination_enc',
        'distance_bucket_enc', 'weight_bucket_enc',
    ]

    scaler = StandardScaler()
    if fit:
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
        joblib.dump(scaler, SCALER_PATH)
    else:
        scaler = joblib.load(SCALER_PATH)
        df[feature_cols] = scaler.transform(df[feature_cols])

    return df[feature_cols], df['delayed'] if 'delayed' in df.columns else None, feature_cols

if __name__ == '__main__':
    df = pd.read_csv(DATA_PATH)
    X, y, cols = build_features(df, fit=True)
    out = pd.concat([X, y], axis=1)
    out.to_csv(OUTPUT_PATH, index=False)
    print(f"Features saved → {OUTPUT_PATH}")
    print(f"Feature columns: {cols}")
