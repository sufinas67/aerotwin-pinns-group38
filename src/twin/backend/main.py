"""FastAPI app for the AeroTwin dashboard."""
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from integration import get_module_status

from alarms import generate_alarms
from comparison import compare_models
from loss_analysis import analyze_loss_weights, calculate_total_loss
from monitoring import monitor_sensors
from pinn_model import load_model, predict_temperature, checkpoint_metadata

app = FastAPI(title="AeroTwin API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CHECKPOINT = Path(__file__).resolve().parent / "artifacts" / "pinn_heat_model.pt"
_pinn_cache = None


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


class PredictionRequest(BaseModel):
    points: list[list[float]]


def safe(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (ValueError, KeyError) as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.get("/api/health")
def health():
    return {"status": "ok"}

@app.get("/api/integration/modules")
def integration_modules():
    return get_module_status()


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


@app.get("/api/pinn/status")
def pinn_status():
    return {
        "checkpoint_exists": CHECKPOINT.exists(),
        "message": "Trained PINN checkpoint available." if CHECKPOINT.exists()
        else "Train the PINN first: python train_pinn.py",
    }


@app.get("/api/pinn/metadata")
def pinn_metadata():
    if not CHECKPOINT.exists():
        raise HTTPException(status_code=503, detail="PINN not trained. Run python train_pinn.py first.")
    global _pinn_cache
    if _pinn_cache is None:
        _pinn_cache = load_model(CHECKPOINT)
    return checkpoint_metadata(_pinn_cache[1])


@app.post("/api/pinn/predict")
def pinn_predict(body: PredictionRequest):
    if not CHECKPOINT.exists():
        raise HTTPException(status_code=503, detail="PINN not trained. Run python train_pinn.py first.")
    global _pinn_cache
    try:
        if _pinn_cache is None:
            _pinn_cache = load_model(CHECKPOINT)
        values = predict_temperature(_pinn_cache[0], body.points)
        return {"predictions_c": values, "count": len(values), "model": "AeroTwin HeatPINN"}
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
