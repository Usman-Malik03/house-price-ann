"""
app.py
------
Flask web application for the California Housing Price ANN predictor.

Run:  python app.py
Then open:  http://127.0.0.1:5000
"""

import os, json
import numpy as np
from flask import Flask, render_template, request, jsonify
from tensorflow import keras
import joblib

app = Flask(__name__)

# ── Load model & scaler once at startup ───────────────────────────────────────
MODEL_PATH  = os.path.join('model', 'ann_model.keras')
SCALER_PATH = os.path.join('model', 'scaler.pkl')
METRICS_PATH = os.path.join('model', 'metrics.json')

model  = keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

with open(METRICS_PATH) as f:
    metrics = json.load(f)

print(f"Model loaded. Test R²={metrics.get('test_r2')}")
# ──────────────────────────────────────────────────────────────────────────────


@app.route('/')
def index():
    """Render main page with model metrics."""
    return render_template('index.html', metrics=metrics)


@app.route('/predict', methods=['POST'])
def predict():
    """
    Accepts a JSON body:
    {
      "MedInc": 3.5, "HouseAge": 20, "AveRooms": 5.0, "AveBedrms": 1.1,
      "Population": 800, "AveOccup": 2.5, "Latitude": 34.0, "Longitude": -118.0
    }
    Returns: { "prediction": 2.45, "price_usd": 245000 }
    """
    data = request.get_json()

    feature_order = [
        'MedInc', 'HouseAge', 'AveRooms', 'AveBedrms',
        'Population', 'AveOccup', 'Latitude', 'Longitude'
    ]

    try:
        features = np.array([[float(data[k]) for k in feature_order]])
    except (KeyError, ValueError) as e:
        return jsonify({'error': f'Missing or invalid field: {e}'}), 400

    features_scaled = scaler.transform(features)
    prediction      = float(model.predict(features_scaled, verbose=0)[0][0])
    prediction      = max(0.5, min(5.0, prediction))   # clip to dataset range

    return jsonify({
        'prediction': round(prediction, 4),
        'price_usd':  int(prediction * 100_000)
    })


@app.route('/api/metrics')
def api_metrics():
    return jsonify(metrics)


if __name__ == '__main__':
    app.run(debug=True, port=5000)
