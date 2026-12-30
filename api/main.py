
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
FEATURE_PATH = BASE_DIR / "models" / "feature_names.joblib"


# ==========================================
# 2. INITIALIZE APPLICATION
# ==========================================

app = FastAPI(
    title="Breast Cancer Prediction API",
    description=(
        "Educational ML classification API using "
        "Logistic Regression and SHAP explainability."
    ),
    version="1.0.0"
)


# ==========================================
# 3. LOAD MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

if not FEATURE_PATH.exists():
    raise FileNotFoundError(
        f"Feature names not found: {FEATURE_PATH}"
    )

feature_names = joblib.load(FEATURE_PATH)


# ==========================================
# 4. REQUEST SCHEMA
# ==========================================

class PredictionRequest(BaseModel):

    features: dict[str, float] = Field(
        ...,
        description="Dictionary containing all 30 tumour measurements."
    )


# ==========================================
# 5. ROOT ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "Breast Cancer Prediction API",
        "status": "running",
        "version": "1.0.0",
        "documentation": "/docs"
    }


# ==========================================
# 6. HEALTH CHECK
# ==========================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# ==========================================
# 7. FEATURE INFORMATION
# ==========================================

@app.get("/features")
def get_features():

    return {
        "total_features": len(feature_names),
        "feature_names": feature_names
    }


# ==========================================
# 8. PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
def predict(request: PredictionRequest):

    try:

        supplied_features = request.features

        # Check missing features
        missing = [
            name for name in feature_names
            if name not in supplied_features
        ]

        # Check unexpected features
        extra = [
            name for name in supplied_features
            if name not in feature_names
        ]

        if missing or extra:

            raise HTTPException(
                status_code=422,
                detail={
                    "missing_features": missing,
                    "unexpected_features": extra
                }
            )

        # Preserve exact training feature order
        input_data = pd.DataFrame(
            [[supplied_features[name] for name in feature_names]],
            columns=feature_names
        )

        # Validate numeric values
        if not np.isfinite(input_data.to_numpy()).all():

            raise HTTPException(
                status_code=422,
                detail="All feature values must be finite numbers."
            )

        # Prediction
        prediction = int(model.predict(input_data)[0])

        probabilities = model.predict_proba(input_data)[0]

        diagnosis = {
            0: "Malignant",
            1: "Benign"
        }

        return {
            "prediction": diagnosis[prediction],
            "predicted_class": prediction,
            "probabilities": {
                "malignant": float(probabilities[0]),
                "benign": float(probabilities[1])
            },
            "model": "Logistic Regression",
            "disclaimer": (
                "Educational demonstration only. "
                "Not intended for medical diagnosis."
            )
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal error."
        ) from error
