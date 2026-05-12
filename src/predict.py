import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import tensorflow as tf

OUTPUTS = Path(__file__).parent.parent / 'outputs'

def predict(input_df: pd.DataFrame, model_type: str = 'nn') -> pd.DataFrame:
    from feature_engineering import build_features
    X, _, _ = build_features(input_df, fit=False)

    if model_type == 'lr':
        model = joblib.load(OUTPUTS / 'logistic_model.pkl')
        probs = model.predict_proba(X.values)[:, 1]
    else:
        model = tf.keras.models.load_model(OUTPUTS / 'nn_model.keras')
        probs = model.predict(X.values).flatten()

    result = input_df[['shipment_id']].copy()
    result['delay_probability'] = np.round(probs, 4)
    result['predicted_delayed'] = (probs > 0.5).astype(int)
    result['risk_level'] = pd.cut(probs,
        bins=[0, 0.3, 0.6, 1.0],
        labels=['Low', 'Medium', 'High'])
    return result

if __name__ == '__main__':
    sample = pd.DataFrame([{
        'shipment_id': 'SHP_TEST_001',
        'carrier': 'FedEx',
        'origin': 'Chicago',
        'destination': 'Phoenix',
        'weather_condition': 'Snow',
        'shipment_type': 'Standard',
        'distance_km': 2800,
        'weight_kg': 45.0,
        'num_stops': 4,
        'historical_ontime_rate': 0.82,
        'delayed': 0,
    }])
    result = predict(sample, model_type='nn')
    print(result.to_string(index=False))
