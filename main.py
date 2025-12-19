from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any
from catboost import CatBoostClassifier
import pandas as pd
import joblib

# =========================
# Load model & metadata
# =========================
MODEL_PATH = "crop_type_simple.cbm"
META_PATH = "crop_type_simple_meta.pkl"

model = CatBoostClassifier()
model.load_model(MODEL_PATH)

meta = joblib.load(META_PATH)
FEATURE_COLUMNS = meta["feature_columns"]
CATEGORICAL_COLUMNS = meta["categorical_columns"]

# =========================
# FastAPI app
# =========================
app = FastAPI(title="Crop Type Predictor (Simple)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # ok for demo; restrict later
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# Request schema
# =========================
class PredictRequest(BaseModel):
    data: Dict[str, Any]

@app.get("/")
def root():
    return {"message": "Crop Type Prediction API (Simple) is running"}

@app.post("/predict")
def predict(req: PredictRequest):
    row = req.data

    # Check missing features
    missing = [c for c in FEATURE_COLUMNS if c not in row]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing features: {missing}"
        )

    # Build dataframe
    X = pd.DataFrame([row])[FEATURE_COLUMNS]

    # Ensure categorical columns are strings
    for col in CATEGORICAL_COLUMNS:
        X[col] = X[col].astype(str)

    pred = model.predict(X)
    crop = pred[0]

    return {
        "crop_type": str(crop),
        "input": row
    }
