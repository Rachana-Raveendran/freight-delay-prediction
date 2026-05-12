import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)

CARRIERS = ['FedEx', 'UPS', 'DHL', 'USPS', 'XPO Logistics', 'J.B. Hunt', 'Werner', 'Schneider']
ORIGINS = ['Chicago', 'Los Angeles', 'New York', 'Houston', 'Dallas', 'Atlanta', 'Seattle', 'Miami']
DESTINATIONS = ['Phoenix', 'Philadelphia', 'San Antonio', 'San Diego', 'Portland', 'Denver', 'Boston', 'Detroit']
WEATHER = ['Clear', 'Rain', 'Snow', 'Fog', 'Storm']
SHIPMENT_TYPES = ['Standard', 'Express', 'Overnight', 'Economy']

def generate_shipments(n=50000):
    carrier = np.random.choice(CARRIERS, n)
    origin = np.random.choice(ORIGINS, n)
    destination = np.random.choice(DESTINATIONS, n)
    weather = np.random.choice(WEATHER, n, p=[0.5, 0.2, 0.1, 0.1, 0.1])
    shipment_type = np.random.choice(SHIPMENT_TYPES, n, p=[0.5, 0.25, 0.15, 0.1])
    distance_km = np.random.randint(100, 3000, n)
    weight_kg = np.round(np.random.exponential(20, n), 2)
    num_stops = np.random.randint(0, 6, n)

    carrier_ontime = {c: np.random.uniform(0.7, 0.97) for c in CARRIERS}
    weather_risk = {'Clear': 0.0, 'Rain': 0.1, 'Fog': 0.15, 'Snow': 0.25, 'Storm': 0.4}

    delay_prob = np.array([
        0.05
        + (distance_km[i] / 3000) * 0.15
        + weather_risk[weather[i]]
        + (1 - carrier_ontime[carrier[i]]) * 0.3
        + (num_stops[i] / 5) * 0.1
        + (0.05 if shipment_type[i] == 'Economy' else 0)
        for i in range(n)
    ])
    delay_prob = np.clip(delay_prob, 0, 1)
    delayed = (np.random.rand(n) < delay_prob).astype(int)

    df = pd.DataFrame({
        'shipment_id': [f'SHP{str(i).zfill(6)}' for i in range(n)],
        'carrier': carrier,
        'origin': origin,
        'destination': destination,
        'weather_condition': weather,
        'shipment_type': shipment_type,
        'distance_km': distance_km,
        'weight_kg': weight_kg,
        'num_stops': num_stops,
        'historical_ontime_rate': [round(carrier_ontime[c], 3) for c in carrier],
        'delayed': delayed,
    })
    return df

if __name__ == '__main__':
    df = generate_shipments(50000)
    out = Path(__file__).parent.parent / 'data' / 'shipments.csv'
    df.to_csv(out, index=False)
    print(f"Generated {len(df):,} shipments → {out}")
    print(f"Delay rate: {df['delayed'].mean():.1%}")
