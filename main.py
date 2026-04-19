from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

app = FastAPI(title="Fraud Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

bundle   = joblib.load(Path(__file__).parent / "fraud_model.pkl")
pipeline  = bundle["pipeline"]
THRESHOLD = bundle["threshold"]
FEATURES  = bundle["features"]
IMPORTANCES = bundle["feature_importances"]

MERCHANT_CATEGORIES = ["groceries", "gas_station", "online_retail", "travel",
                        "restaurants", "electronics", "atm_withdrawal", "other"]


class TransactionInput(BaseModel):
    amount: float
    hour: int
    day_of_week: int
    distance_from_home: float
    distance_from_last_txn: float
    ratio_to_median: float
    txn_count_1h: int
    merchant_category: str
    repeat_retailer: int
    used_chip: int
    used_pin: int
    online_order: int


class FraudResult(BaseModel):
    fraud_probability: float
    decision: str           # FRAUD / REVIEW / CLEAR
    risk_level: str         # HIGH / MEDIUM / LOW
    risk_factors: List[str]
    confidence: str


def get_risk_factors(txn: TransactionInput, prob: float) -> List[str]:
    factors = []
    if txn.amount > 2000:
        factors.append(f"High transaction amount (${txn.amount:,.0f})")
    if txn.distance_from_home > 200:
        factors.append(f"Far from home location ({txn.distance_from_home:.0f} km)")
    if txn.distance_from_last_txn > 100:
        factors.append(f"Large jump from last transaction ({txn.distance_from_last_txn:.0f} km)")
    if txn.hour in list(range(0, 5)) + [23]:
        factors.append(f"Unusual transaction hour ({txn.hour}:00)")
    if txn.ratio_to_median > 3:
        factors.append(f"Amount is {txn.ratio_to_median:.1f}x above typical spend")
    if txn.txn_count_1h >= 4:
        factors.append(f"High transaction velocity ({txn.txn_count_1h} txns in last hour)")
    if not txn.used_chip and not txn.online_order:
        factors.append("Card swiped without chip — possible card clone")
    if not txn.used_pin and not txn.online_order:
        factors.append("No PIN used on in-person transaction")
    if txn.online_order and not txn.repeat_retailer:
        factors.append("Online order at new/unknown merchant")
    if txn.merchant_category in ["electronics", "atm_withdrawal"] and prob > 0.3:
        factors.append(f"High-risk merchant category ({txn.merchant_category.replace('_', ' ').title()})")
    return factors if factors else ["No specific risk indicators detected"]


@app.post("/predict", response_model=FraudResult)
def predict(txn: TransactionInput):
    df = pd.DataFrame([txn.model_dump()])
    df = df[FEATURES]

    prob = float(pipeline.predict_proba(df)[0, 1])

    review_thr = THRESHOLD * 0.55
    if prob >= THRESHOLD:
        decision   = "FRAUD"
        risk_level = "HIGH"
    elif prob >= review_thr:
        decision   = "REVIEW"
        risk_level = "MEDIUM"
    else:
        decision   = "CLEAR"
        risk_level = "LOW"

    if prob >= 0.75:
        confidence = "Very High"
    elif prob >= 0.50:
        confidence = "High"
    elif prob >= 0.30:
        confidence = "Moderate"
    else:
        confidence = "Low"

    return FraudResult(
        fraud_probability=round(prob, 4),
        decision=decision,
        risk_level=risk_level,
        risk_factors=get_risk_factors(txn, prob),
        confidence=confidence,
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "XGBoost Fraud Detector",
        "threshold": THRESHOLD,
        "metrics": bundle.get("metrics", {}),
    }
