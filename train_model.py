"""
train_model.py
--------------
Trains a 4-layer ANN on the California Housing dataset.
Saves the trained model and scaler to the model/ directory.

Run: python train_model.py
"""

import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from tensorflow import keras
from tensorflow.keras import layers
import joblib


# ── Hyperparameters ────────────────────────────────────────────────────────────
EPOCHS      = 80
BATCH_SIZE  = 32
VAL_SPLIT   = 0.15
TEST_SIZE   = 0.20
RANDOM_SEED = 42
# ──────────────────────────────────────────────────────────────────────────────


def build_model(input_dim: int) -> keras.Model:
    """Build the ANN architecture."""
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.1),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ], name='ANN_HousePrice')
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


def save_plots(history, y_test, y_pred, r2: float) -> None:
    """Save training history and scatter plot to static/."""
    os.makedirs('static', exist_ok=True)

    # Training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history['loss'], label='Train Loss')
    ax1.plot(history.history['val_loss'], label='Val Loss')
    ax1.set_title('Training Loss (MSE)')
    ax1.set_xlabel('Epoch')
    ax1.legend()

    ax2.plot(history.history['mae'], label='Train MAE')
    ax2.plot(history.history['val_mae'], label='Val MAE')
    ax2.set_title('Training MAE')
    ax2.set_xlabel('Epoch')
    ax2.legend()

    plt.tight_layout()
    plt.savefig('static/training_history.png', dpi=100)
    plt.close()

    # Actual vs Predicted scatter
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_test, y_pred, alpha=0.4, s=15, color='steelblue', label='Samples')
    mn, mx = y_test.min(), y_test.max()
    ax.plot([mn, mx], [mn, mx], 'r--', lw=1.5, label='Perfect Fit')
    ax.set_xlabel('Actual Price (×$100k)')
    ax.set_ylabel('Predicted Price (×$100k)')
    ax.set_title(f'Actual vs Predicted  (R²={r2:.3f})')
    ax.legend()
    plt.tight_layout()
    plt.savefig('static/scatter_plot.png', dpi=100)
    plt.close()

    print("Plots saved to static/")


def main():
    # 1. Load data
    if not os.path.exists('california_housing.csv'):
        print("Dataset not found. Running generate_dataset.py first...")
        import generate_dataset
        generate_dataset.generate_dataset()

    df = pd.read_csv('california_housing.csv')
    X  = df.drop('MedHouseVal', axis=1).values
    y  = df['MedHouseVal'].values
    print(f"Dataset loaded: {df.shape}")

    # 2. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )

    # 3. Scale
    scaler    = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # 4. Build & train
    model = build_model(input_dim=X.shape[1])
    model.summary()

    history = model.fit(
        X_train_s, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VAL_SPLIT,
        verbose=1
    )

    # 5. Evaluate
    loss, mae = model.evaluate(X_test_s, y_test, verbose=0)
    y_pred    = model.predict(X_test_s, verbose=0).flatten()
    r2        = r2_score(y_test, y_pred)
    print(f"\nTest MSE : {loss:.4f}")
    print(f"Test MAE : {mae:.4f}  (≈ ${mae*100_000:.0f})")
    print(f"R² Score : {r2:.4f}")

    # 6. Save artefacts
    os.makedirs('model', exist_ok=True)
    model.save('model/ann_model.keras')
    joblib.dump(scaler, 'model/scaler.pkl')

    metrics = {
        'test_mse': round(float(loss), 4),
        'test_mae': round(float(mae),  4),
        'test_r2':  round(float(r2),   4)
    }
    with open('model/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print("Model saved → model/ann_model.keras")
    print("Scaler saved → model/scaler.pkl")
    print("Metrics saved → model/metrics.json")

    # 7. Plots
    save_plots(history, y_test, y_pred, r2)
    print("\nTraining complete!")


if __name__ == '__main__':
    main()
