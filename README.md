# 🏡 House Price Prediction – California Housing (ANN)

A complete Artificial Neural Network project for predicting California median house prices, built with TensorFlow/Keras and served via a Flask web application.

---

## 📁 Project Structure

```
house_price_ann/
├── california_housing.csv      # Dataset (5,000 samples)
├── generate_dataset.py         # Script to regenerate the dataset
├── train_model.py              # ANN training script
├── app.py                      # Flask web application
├── index.html                  # Standalone HTML (open directly in browser)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── model/                      # Generated after training
│   ├── ann_model.keras         # Trained ANN model
│   ├── scaler.pkl              # Fitted StandardScaler
│   └── metrics.json            # Test metrics (MAE, MSE, R²)
│
├── static/                     # Generated after training
│   ├── training_history.png    # Loss & MAE curves
│   └── scatter_plot.png        # Actual vs Predicted scatter
│
└── templates/
    └── index.html              # Flask HTML template
```

---

## ⚙️ Setup (VS Code / Any Terminal)

### Step 1 – Create a virtual environment

```bash
python -m venv venv
```

Activate it:
- **Windows:** `venv\Scripts\activate`
- **Mac/Linux:** `source venv/bin/activate`

### Step 2 – Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Option A — Full Flask App (recommended)

```bash
python app.py
```

Then open your browser at: **http://127.0.0.1:5000**

---

### Option B — Retrain the model

If you want to retrain from scratch:

```bash
python train_model.py
```

This will:
1. Load `california_housing.csv`
2. Train the ANN for 80 epochs
3. Save `model/ann_model.keras`, `model/scaler.pkl`, `model/metrics.json`
4. Save `static/training_history.png` and `static/scatter_plot.png`

---

### Option C — View HTML directly

Double-click `index.html` to open it in any browser.  
*(Prediction button requires Flask to be running)*

---

## 🧠 ANN Architecture

| Layer   | Units | Activation | Parameters |
|---------|-------|------------|------------|
| Input   | 8     | —          | 0          |
| Dense 1 | 128   | ReLU       | 1,152      |
| Dropout | —     | p = 0.20   | 0          |
| Dense 2 | 64    | ReLU       | 8,256      |
| Dropout | —     | p = 0.10   | 0          |
| Dense 3 | 32    | ReLU       | 2,080      |
| Output  | 1     | Linear     | 33         |
| **Total** | | | **11,521** |

- **Optimizer:** Adam
- **Loss:** Mean Squared Error (MSE)
- **Epochs:** 80 · **Batch Size:** 32

---

## 📊 Dataset Features

| Feature    | Description                              |
|------------|------------------------------------------|
| MedInc     | Median household income (×$10k)          |
| HouseAge   | Median house age in block group (years)  |
| AveRooms   | Average rooms per household              |
| AveBedrms  | Average bedrooms per household           |
| Population | Block group population                   |
| AveOccup   | Average household occupancy              |
| Latitude   | Latitude of block group                  |
| Longitude  | Longitude of block group                 |

**Target:** `MedHouseVal` — Median house value in units of $100,000

---

## 📈 Model Performance

| Metric  | Value  |
|---------|--------|
| R²      | ~0.963 |
| MAE     | ~0.22  |
| MAE USD | ~$22,000 |

---

## 🌐 API Endpoints

| Endpoint       | Method | Description               |
|----------------|--------|---------------------------|
| `/`            | GET    | Main web UI               |
| `/predict`     | POST   | JSON prediction endpoint  |
| `/api/metrics` | GET    | Model performance metrics |

### Example POST to `/predict`

```json
{
  "MedInc": 3.5,
  "HouseAge": 20,
  "AveRooms": 5.0,
  "AveBedrms": 1.1,
  "Population": 800,
  "AveOccup": 2.5,
  "Latitude": 34.0,
  "Longitude": -118.0
}
```

**Response:**
```json
{
  "prediction": 1.684,
  "price_usd": 168400
}
```

---

## 🛠 Tech Stack

- **Python 3.10+**
- **TensorFlow / Keras** — ANN model
- **scikit-learn** — preprocessing, metrics
- **Flask** — web server
- **Matplotlib** — training plots
- **Joblib** — model serialization

---

*Built as an academic ANN demonstration project.*
