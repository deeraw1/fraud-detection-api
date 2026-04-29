# Fraud Detection API

FastAPI backend serving the Isolation Forest and autoencoder fraud detection models. Accepts transaction feature vectors and returns anomaly scores and risk classifications.

## Endpoints

| Method | Route | Description |
|---|---|---|
| POST | `/predict` | Score a single transaction — returns anomaly score and risk label |
| POST | `/predict/batch` | Score a batch of transactions |
| GET | `/health` | Health check |
| GET | `/model/info` | Model metadata and performance metrics |

## Request Schema

```json
{
  "amount": 15000.0,
  "merchant_category": "electronics",
  "hour_of_day": 2,
  "day_of_week": 6,
  "account_age_days": 45,
  "transaction_count_24h": 12,
  "amount_zscore": 3.8
}
```

## Response Schema

```json
{
  "anomaly_score": 0.87,
  "risk_label": "HIGH",
  "isolation_forest_score": -0.23,
  "threshold": 0.5,
  "flagged": true
}
```

## Models

- **Isolation Forest** — scikit-learn, trained on synthetic transaction data with injected anomalies
- **Threshold** — optimised on precision/recall curve from `train.py`
- Model artefact: `fraud_model.pkl` (joblib serialised bundle)

## Tech Stack

- **Python 3.11**
- **FastAPI** — REST API framework
- **scikit-learn** — Isolation Forest
- **joblib** — model serialisation
- **Render** — deployment (`render.yaml` included)

## Run Locally

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

API docs at [http://localhost:8000/docs](http://localhost:8000/docs)

## Retrain Model

```bash
pip install -r requirements_train.txt
python train.py
```

---

Built by [Muhammed Adediran](https://adediran.xyz/contact)
