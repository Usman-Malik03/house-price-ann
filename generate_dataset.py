"""
generate_dataset.py
-------------------
Generates a synthetic California-style housing dataset (5,000 samples).
The features mirror the real California Housing dataset from sklearn:
  MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude
Target: MedHouseVal (median house value in units of $100,000)

Run: python generate_dataset.py
"""

import numpy as np
import pandas as pd

def generate_dataset(n=5000, seed=42):
    np.random.seed(seed)

    MedInc     = np.random.uniform(0.5, 15, n)
    HouseAge   = np.random.uniform(1, 52, n)
    AveRooms   = np.random.uniform(1, 10, n)
    AveBedrms  = np.clip(np.random.uniform(0.5, 2.5, n), 0.5, AveRooms - 0.5)
    Population = np.random.uniform(100, 5000, n)
    AveOccup   = np.random.uniform(1, 6, n)
    Latitude   = np.random.uniform(32.5, 42, n)
    Longitude  = np.random.uniform(-124, -114, n)
    noise      = np.random.normal(0, 0.3, n)

    MedHouseVal = (
        0.45 * MedInc
        + 0.10 * (52 - HouseAge) / 52
        + 0.08 * AveRooms
        + 0.05 * (1 / AveOccup)
        - 0.10 * np.abs(Latitude - 34) / 10
        + noise
    ).clip(0.5, 5)

    df = pd.DataFrame({
        'MedInc':      MedInc,
        'HouseAge':    HouseAge,
        'AveRooms':    AveRooms,
        'AveBedrms':   AveBedrms,
        'Population':  Population,
        'AveOccup':    AveOccup,
        'Latitude':    Latitude,
        'Longitude':   Longitude,
        'MedHouseVal': MedHouseVal
    })

    df.to_csv('california_housing.csv', index=False)
    print(f"Dataset saved: california_housing.csv  shape={df.shape}")
    print(df.head(3))
    return df


if __name__ == '__main__':
    generate_dataset()
