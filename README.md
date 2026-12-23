# Module 3: Digital Twin Dashboard (`src/twin/`)

**Maintainer:** Piyush Kumar (`intern-piyush`)  
**Project:** AeroTwin: PINNs (Group 38)  
**Target Completion:** December 24, 2026

## Overview

This module implements an interactive Digital Twin Dashboard for monitoring and visualizing PINN-related simulation data. It integrates a React + Vite frontend with a Python FastAPI backend to provide model comparison, sensor monitoring, threshold-based alarms, loss analysis, and 3D turbine blade visualization.

The dashboard supports monitoring workflows, visualization of temperature distributions, and analysis of model performance. Demo and simulated data are clearly distinguished from physically validated results.

## Files

### Backend (`src/twin/backend/`)

- `main.py` — FastAPI application and API endpoint integration.
- `comparison.py` — Model comparison using evaluation metrics such as MAE, RMSE, and R².
- `monitoring.py` — Sensor monitoring and processing of sensor readings.
- `alarms.py` — Threshold-based alarm detection.
- `loss_analysis.py` — PINN loss analysis and loss-component evaluation.
- `pinn_model.py` — PINN model implementation used by the Digital Twin module.
- `train_pinn.py` — PINN training workflow and training-history generation.
- `requirements.txt` — Python dependencies required to run the backend.

### Frontend (`src/twin/frontend/`)

- `src/App.jsx` — Main Digital Twin Dashboard interface.
- `src/Blade3D.jsx` — 3D turbine blade visualization and temperature distribution.
- `src/index.css` — Dashboard styling and responsive layout.
- `src/main.jsx` — React application entry point.
- `package.json` — Frontend dependencies and scripts.

### Supporting Files (`src/twin/`)

- `collocation.py` — Generation of collocation points and blade geometry data.
- `pinn_baseline.py` — Baseline model functionality.
- `preprocess.py` — Data preprocessing utilities.

## Key Features

- **Model Comparison:** Compare PINN and baseline neural network performance using evaluation metrics.
- **Sensor Monitoring:** Monitor sensor readings through the dashboard.
- **Threshold-Based Alarms:** Detect abnormal readings and maintain alarm events.
- **Loss Analysis:** Analyze training loss components and their behavior.
- **3D Blade Visualization:** Visualize turbine blade geometry and temperature distribution.
- **Backend Integration:** Connect the React frontend with FastAPI endpoints.
- **PINN Training:** Train the heat PINN and save model and training-history artifacts.

## Quick Run

### 1. Start the Backend

```bash
cd src/twin/backend
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Backend API documentation:

`http://127.0.0.1:8000/docs`

### 2. Start the Frontend

Open a second terminal:

```bash
cd src/twin/frontend
npm install
npm run dev
```

Open the local URL displayed in the terminal, usually:

`http://localhost:5173`

### 3. Train the PINN

From the project root:

```bash
python -m src.twin.backend.train_pinn
```

**Note:** Demo sensor readings, illustrative model-comparison values, and simulated blade temperatures must not be presented as real-world sensor measurements or scientifically validated PINN predictions.