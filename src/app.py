from __future__ import annotations

import os
from threading import Lock
from typing import TYPE_CHECKING

from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from src.explainability import ExplanationService

# Load trained Random Forest model
saved_data = joblib.load("models/random_forest.joblib")
model = saved_data


def _parse_cors_allowed_origins(value: str | None) -> list[str]:
    origins = [
        origin.strip()
        for origin in (value or "").split(",")
        if origin.strip()
    ]
    if not origins:
        return ["http://localhost:5173"]
    if any("*" in origin for origin in origins):
        raise ValueError("CORS_ALLOWED_ORIGINS must contain explicit origins, not '*'.")
    return origins


CORS_ALLOWED_ORIGINS = _parse_cors_allowed_origins(
    os.getenv("CORS_ALLOWED_ORIGINS")
)

app = FastAPI(
    title="PrediCore — AI-Powered Predictive Maintenance System API",
    description="PrediCore API for experimental machine failure prediction using the AI4I 2020 synthetic dataset.",
    version="1.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Input data structure
class MachineData(BaseModel):
    machine_type: str = Field(pattern="^[L M H]$".replace(" ", ""))

    air_temperature: float = Field(gt=0)
    process_temperature: float = Field(gt=0)
    rotational_speed: float = Field(gt=0)
    torque: float = Field(gt=0)
    tool_wear: float = Field(ge=0)


def machine_data_to_frame(data: MachineData):
    return pd.DataFrame([{
        "Type": data.machine_type,
        "Air temperature [K]": data.air_temperature,
        "Process temperature [K]": data.process_temperature,
        "Rotational speed [rpm]": data.rotational_speed,
        "Torque [Nm]": data.torque,
        "Tool wear [min]": data.tool_wear
    }])


_explanation_service_lock = Lock()
_explanation_service: ExplanationService | None = None


def get_explanation_service() -> ExplanationService:
    global _explanation_service

    service = _explanation_service
    if service is None:
        with _explanation_service_lock:
            service = _explanation_service
            if service is None:
                from src.explainability import ExplanationService

                service = ExplanationService(model)
                _explanation_service = service
    return service


@app.get("/")
def home():
    return {
        "message": "PrediCore API is running!"
    }


@app.post("/predict")
def predict(data: MachineData):

    input_data = machine_data_to_frame(data)

    prediction = int(model.predict(input_data)[0])
    class_probabilities = model.predict_proba(input_data)[0]
    probability = float(class_probabilities[1])

    return {
        "prediction": prediction,
        "result": "Failure" if prediction == 1 else "Normal",
        "failure_probability": round(probability, 4),
        "model": "Random Forest",
        "notice": "Experimental prediction using the AI4I 2020 synthetic dataset."
    }


@app.post("/explain")
def explain(data: MachineData):
    from src.explainability import ExplanationError

    try:
        return get_explanation_service().explain(machine_data_to_frame(data))
    except ExplanationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
