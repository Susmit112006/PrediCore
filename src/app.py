from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.explainability import ExplanationError, ExplanationService

# Load trained Random Forest model
saved_data = joblib.load("models/random_forest.joblib")
model = saved_data

app = FastAPI(
    title="PrediCore — AI-Powered Predictive Maintenance System API",
    description="PrediCore API for experimental machine failure prediction using the AI4I 2020 synthetic dataset.",
    version="1.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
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


explanation_service = ExplanationService(model)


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
    try:
        return explanation_service.explain(machine_data_to_frame(data))
    except ExplanationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
