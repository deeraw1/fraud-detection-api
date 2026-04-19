"""
Fraud Detection Model — Data Generation + Training
===================================================
Generates 150k synthetic card transactions with realistic fraud patterns,
trains XGBoost, saves clean production bundle.

Run:
    pip install -r requirements_train.txt
    python generate_and_train.py
"""

import json, warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.pipeline        import Pipeline
from sklearn.compose         import ColumnTransformer
from sklearn.preprocessing   import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics         import (
    roc_auc_score, average_precision_score, classification_report, roc_curve
)
import xgboost as xgb

warnings.filterwarnings("ignore")

MODEL_OUT  = Path("fraud_model.pkl")
REPORT_OUT = Path("training_report.json")

NUMERIC_FEATURES     = ["amount", "hour", "day_of_week", "distance_from_home",
                         "distance_from_last_txn", "ratio_to_median", "txn_count_1h"]
CATEGORICAL_FEATURES = ["merchant_category"]
BINARY_FEATURES      = ["repeat_retailer", "used_chip", "used_pin", "online_order"]
ALL_FEATURES         = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
TARGET               = "is_fraud"

MERCHANT_CATEGORIES = ["groceries", "gas_station", "online_retail", "travel",
                        "restaurants", "electronics", "atm_withdrawal", "other"]
CAT_CATEGORIES      = [MERCHANT_CATEGORIES]


# ---------------------------------------------------------------------------
def generate_data(n=150_000, fraud_rate=0.035, seed=42, noise=0.25):
    rng = np.random.default_rng(seed)
    n_fraud  = int(n * fraud_rate)
    n_legit  = n - n_fraud

    def legit():
        size = n_legit
        amount       = rng.lognormal(mean=4.5, sigma=1.2, size=size).clip(1, 20000)
        hour         = rng.integers(0, 24, size=size)
        dow          = rng.integers(0, 7,  size=size)
        dist_home    = rng.exponential(scale=15, size=size).clip(0, 2000)
        dist_last    = rng.exponential(scale=5,  size=size).clip(0, 500)
        ratio_median = rng.lognormal(mean=0, sigma=0.4, size=size).clip(0.1, 10)
        txn_1h       = rng.poisson(lam=1.5, size=size).clip(0, 20)
        merchant     = rng.choice(MERCHANT_CATEGORIES, size=size,
                                  p=[0.30, 0.15, 0.18, 0.07, 0.15, 0.06, 0.05, 0.04])
        repeat       = rng.binomial(1, 0.72, size=size)
        chip         = rng.binomial(1, 0.85, size=size)
        pin          = rng.binomial(1, 0.60, size=size)
        online       = rng.binomial(1, 0.25, size=size)
        return (amount, hour, dow, dist_home, dist_last, ratio_median,
                txn_1h, merchant, repeat, chip, pin, online)

    def fraud():
        size = n_fraud
        # Fraud patterns: high amount, odd hours, far from home, no chip/PIN, online
        amount       = rng.lognormal(mean=5.8, sigma=1.5, size=size).clip(50, 50000)
        # Skew toward late night / early morning
        hour         = rng.choice(np.concatenate([np.arange(0,6), np.arange(22,24)]),
                                  size=size)
        dow          = rng.integers(0, 7, size=size)
        dist_home    = rng.exponential(scale=200, size=size).clip(50, 15000)
        dist_last    = rng.exponential(scale=150, size=size).clip(0, 10000)
        ratio_median = rng.lognormal(mean=1.5, sigma=0.8, size=size).clip(1, 50)
        txn_1h       = rng.poisson(lam=4.5, size=size).clip(0, 30)
        merchant     = rng.choice(MERCHANT_CATEGORIES, size=size,
                                  p=[0.05, 0.05, 0.30, 0.20, 0.05, 0.20, 0.10, 0.05])
        repeat       = rng.binomial(1, 0.15, size=size)
        chip         = rng.binomial(1, 0.20, size=size)
        pin          = rng.binomial(1, 0.10, size=size)
        online       = rng.binomial(1, 0.70, size=size)
        return (amount, hour, dow, dist_home, dist_last, ratio_median,
                txn_1h, merchant, repeat, chip, pin, online)

    cols = ["amount", "hour", "day_of_week", "distance_from_home",
            "distance_from_last_txn", "ratio_to_median", "txn_count_1h",
            "merchant_category", "repeat_retailer", "used_chip", "used_pin",
            "online_order"]

    L = legit()
    F = fraud()
    legit_df = pd.DataFrame(dict(zip(cols, L)))
    legit_df[TARGET] = 0
    fraud_df = pd.DataFrame(dict(zip(cols, F)))
    fraud_df[TARGET] = 1

    df = pd.concat([legit_df, fraud_df], ignore_index=True).sample(frac=1, random_state=seed)

    # Add noise to numeric cols to reduce separability
    for col in ["amount", "distance_from_home", "distance_from_last_txn", "ratio_to_median"]:
        df[col] = df[col] * rng.lognormal(mean=0, sigma=noise, size=len(df))
        df[col] = df[col].clip(lower=0)
    print(f"Generated {len(df):,} transactions | Fraud rate: {df[TARGET].mean():.2%}")
    return df


def build_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(categories=CAT_CATEGORIES, handle_unknown="ignore",
                              sparse_output=False, drop="first"), CATEGORICAL_FEATURES),
        ("bin", "passthrough", BINARY_FEATURES),
    ], remainder="drop")


def optimal_threshold(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j = tpr - fpr
    return float(thresholds[np.argmax(j)])


def main():
    df = generate_data()
    X  = df[ALL_FEATURES]
    y  = df[TARGET].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    params = {
        "n_estimators":      600,
        "max_depth":         5,
        "learning_rate":     0.05,
        "subsample":         0.8,
        "colsample_bytree":  0.8,
        "min_child_weight":  5,
        "gamma":             0.5,
        "reg_alpha":         0.1,
        "reg_lambda":        1.5,
        "scale_pos_weight":  (y_train == 0).sum() / (y_train == 1).sum(),
        "eval_metric":       "auc",
        "random_state":      42,
        "n_jobs":            -1,
    }

    print("\nTraining XGBoost fraud detection model...")
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model",        xgb.XGBClassifier(**params)),
    ])
    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)
    ap     = average_precision_score(y_test, y_prob)
    thr    = optimal_threshold(y_test, y_prob)
    y_pred = (y_prob >= thr).astype(int)

    print(f"\nAUC-ROC : {auc:.4f}")
    print(f"AUC-PR  : {ap:.4f}")
    print(f"Threshold: {thr:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

    # Feature importance for API
    feature_names = (
        NUMERIC_FEATURES
        + [f"{CATEGORICAL_FEATURES[0]}_{c}" for c in MERCHANT_CATEGORIES[1:]]
        + BINARY_FEATURES
    )
    importances = dict(zip(
        feature_names,
        pipeline.named_steps["model"].feature_importances_.tolist()
    ))

    bundle = {
        "pipeline":              pipeline,
        "threshold":             round(thr, 4),
        "features":              ALL_FEATURES,
        "numeric_features":      NUMERIC_FEATURES,
        "categorical_features":  CATEGORICAL_FEATURES,
        "binary_features":       BINARY_FEATURES,
        "cat_categories":        CAT_CATEGORIES,
        "feature_importances":   importances,
        "metrics": {
            "auc_roc": round(auc, 4),
            "auc_pr":  round(ap, 4),
            "threshold": round(thr, 4),
        },
    }
    joblib.dump(bundle, MODEL_OUT, compress=3)
    print(f"\nModel saved: {MODEL_OUT}  ({MODEL_OUT.stat().st_size / 1e6:.1f} MB)")

    report = {
        "model":         "XGBoost",
        "training_rows": len(X_train),
        "test_rows":     len(X_test),
        "fraud_rate":    round(float(y.mean()), 4),
        "threshold":     round(thr, 4),
        "metrics":       bundle["metrics"],
    }
    REPORT_OUT.write_text(json.dumps(report, indent=2))
    print(f"Report saved: {REPORT_OUT}")
    print("\nDone.")


if __name__ == "__main__":
    main()
