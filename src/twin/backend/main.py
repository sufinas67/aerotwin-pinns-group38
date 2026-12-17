"""FastAPI app for the AeroTwin dashboard.
Run inside src/twin/backend:  uvicorn main:app --reload --port 8000
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from alarms import generate_alarms
from comparison import compare_models
from loss_analysis import analyze_loss_weights, calculate_total_loss
from monitoring import monitor_sensors

app = FastAPI(title="AeroTwin API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Readings(BaseModel):
    readings: dict[str, float]


class Comparison(BaseModel):
    actual: list[float]
    pinn_predictions: list[float]
    nn_predictions: list[float]


class Experiments(BaseModel):
    experiments: list[dict]


class Loss(BaseModel):
    data_loss: float
    physics_loss: float
    boundary_loss: float
    data_weight: float = 1.0
    physics_weight: float = 1.0
    boundary_weight: float = 1.0


def safe(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (ValueError, KeyError) as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/monitoring")
def monitoring(body: Readings):
    return safe(monitor_sensors, body.readings)


@app.post("/api/alarms")
def alarms(body: Readings):
    return safe(generate_alarms, body.readings)


@app.post("/api/comparison")
def comparison(body: Comparison):
    return safe(compare_models, body.actual, body.pinn_predictions, body.nn_predictions)


@app.post("/api/loss/analyze")
def loss_analyze(body: Experiments):
    return safe(analyze_loss_weights, body.experiments)


@app.post("/api/loss/calculate")
def loss_calculate(body: Loss):
    return {"total_loss": safe(calculate_total_loss, **body.model_dump())}
