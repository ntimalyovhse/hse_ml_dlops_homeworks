import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

# Модель кладёт train-контейнер, api-контейнер только читает
MODEL_PATH = Path("/app/models/model.pkl")
MODEL_VERSION = "airbnb-catboost-v1"

class ListingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    latitude: float
    longitude: float
    accommodates: int = Field(ge=1)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    minimum_nights: float | None = Field(default=None, ge=1)
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)

class PredictionOutput(BaseModel):
    price: float
    version_of_model: str

class BatchInput(BaseModel):
    rows: list[ListingInput] = Field(min_length=1, max_length=100)

class BatchOutput(BaseModel):
    predictions: list[float]
    count: int
    version_of_model: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    with MODEL_PATH.open("rb") as file:
        app.state.model = pickle.load(file)
    print(f"Pipeline loaded from {MODEL_PATH}")
    yield
    app.state.model = None

app = FastAPI(title="Airbnb price API", version=MODEL_VERSION, lifespan=lifespan)

def rows_to_frame(rows: list[ListingInput]) -> pd.DataFrame:
    """Собирает DataFrame, заменяя None на NaN — этого ждёт SimpleImputer."""
    data = []
    for row in rows:
        d = row.model_dump()
        for col in ("bathrooms", "bedrooms", "beds", "minimum_nights"):
            if d[col] is None:
                d[col] = np.nan
        data.append(d)
    return pd.DataFrame(data)

def _ensure_ready() -> None:
    if getattr(app.state, "model", None) is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": hasattr(app.state, "model")}

@app.get("/model")
def model_info():
    _ensure_ready()
    return {
        "version_of_model": MODEL_VERSION,
        "features": list(getattr(app.state.model, "feature_names_in_", [])),
    }

@app.post("/predict", response_model=PredictionOutput)
def predict(data: ListingInput):
    _ensure_ready()
    pred_log = app.state.model.predict(rows_to_frame([data]))[0]
    return {"price": round(float(np.expm1(pred_log)), 3), "version_of_model": MODEL_VERSION}

@app.post("/predict-batch", response_model=BatchOutput)
def predict_batch(data: BatchInput):
    _ensure_ready()
    preds = np.expm1(app.state.model.predict(rows_to_frame(data.rows)))
    return {
        "predictions": preds.tolist(),
        "count": len(preds),
        "version_of_model": MODEL_VERSION,
    }