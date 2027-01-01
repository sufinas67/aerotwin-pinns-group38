# "AeroTwin": Physics-Informed Neural Networks (PINNs)

- **Assignment No.:** ITS/DSML/1800
- **Team:** Team Group No 38 (Lead: Sufia Nasreen)
- **Domain:** Data Science and Machine Learning
- **Project Window:** 05/12/2026 to 05/01/2027

## Modular Work Split (1 Module per Member)
- **Module 1 — Core PINN + Burgers Validation (`src/core/`):** Sufia Nasreen (TL) — 1D viscous Burgers' reference solver, PINN training code, and error evaluation vs. exact/reference solution.
- **Module 2 — Wing-Spar Beam (`src/beam/`):** Forward solve, stiffness identification, and analysis of why stiffness identification is challenging.
- **Module 3 — Digital Twin (`src/twin/`):** PINN vs. plain neural network comparison, streaming health tracking, alarm rule, and loss-weighting study.
- **Module 4 — Fluid Flow (`src/fluid_flow/`):** Data-assimilated Navier-Stokes benchmark + cylinder-wake reconstruction and dashboard.

## Repository Structure
- `src/core/` — Core PINN & Burgers validation scripts
- `src/beam/` — Wing-spar beam solver & stiffness identification
- `src/twin/` — Digital twin health tracking & studies
- `src/fluid_flow/` — Fluid flow & wake analysis scripts
- `data/` — Local datasets (large `.mat` files kept out of git via `.gitignore`)
- `results/` — Experiment outputs, metrics, and plots
- `docs/` — Documentation and reports

## Team Workflow & Rules
- Each member owns their assigned module folder and commits only to their own branch (`intern-<name>`).
- Shared files (`README.md`, final report) are coordinated by the Team Lead (`intern-sufia`) to prevent merge conflicts.

## Overview
Initial workspace and baseline setup for the **AeroTwin** Physics-Informed Neural Networks (PINNs) project under Infotact Solutions.

---

## Module 4 – Fluid Flow (Paresh)

### 1. Module Overview and Objective
Module 4 implements a **data-assimilated downstream wake reconstruction** Physics-Informed Neural Network (PINN) for 2D unsteady incompressible flow past a circular cylinder at Reynolds number $Re = 100$. Using sparse velocity observations $(u, v)$ and the 2D incompressible Navier–Stokes equations, the model reconstructs the velocity field $(u, v)$ and the **unsupervised pressure field** $p$ (up to an additive constant).

### 2. 2D Incompressible Navier–Stokes PINN Methodology
- **Implementation:** `src/fluid_flow/physics.py`, `src/fluid_flow/losses.py`
- **Streamfunction–Pressure Formulation (`formulation: "streamfunction"`):** The network predicts $(\psi, p)$ and computes $u = \frac{\partial \psi}{\partial y}$ and $v = -\frac{\partial \psi}{\partial x}$ via `torch.autograd.grad`, satisfying continuity ($r_c = \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0$) identically.
- **Momentum Residuals ($Re = 100$, $\lambda_1 = 1.0$, $\lambda_2 = \nu = 0.01$):**
  - $r_u = u_t + \lambda_1 (u u_x + v u_y) + p_x - \lambda_2 (u_{xx} + u_{yy}) = 0$
  - $r_v = v_t + \lambda_1 (u v_x + v v_y) + p_y - \lambda_2 (v_{xx} + v_{yy}) = 0$
- **Loss Function:** `loss_total = 1.0 * loss_data(u, v) + 1.0 * loss_pde(r_u, r_v)` (`boundary = 0.0`, `initial = 0.0`; pressure $p$ is unsupervised).

### 3. Dataset Information
- **File:** `data/raw/cylinder_nektar_wake.mat` (Raissi et al., 2019 Nektar++ $Re = 100$ benchmark; `24,081,984` bytes, not committed to Git)
- **Schema & Loader (`src/fluid_flow/data_loader.py`):** `X_star (5000, 2)`, `t (200, 1)`, `U_star (5000, 2, 200)`, `p_star (5000, 200)` flattened to `1,000,000` `float32` spatio-temporal points with zero `NaN`/`Inf` values.
- **Domain Bounds:** $x \in [1.0, 8.0]$, $y \in [-2.0, 2.0]$, $t \in [0.0, 19.9]$ ($\Delta t = 0.1$).

### 4. Model Architecture and Hyperparameters
- **Model (`src/fluid_flow/model.py`):** `CylinderPINN` — `8` hidden layers $\times$ `32` neurons, `tanh` activation, Xavier normal weights, zero biases, and built-in $[-1, 1]^3$ coordinate normalization inside `forward()`.
- **Config (`configs/fluid_flow.yaml`):** `num_train_samples: 5000`, `num_collocation_samples: 5000`, `batch_size: 2500`, `lr_adam: 0.001`, `epochs_adam: 5000`, `lbfgs_max_iter: 500`.

### 5. Adam and L-BFGS Training
- **Stage 1 (Adam, `src/fluid_flow/train.py`):** `5,000` epochs on `2,500`-point mini-batches with deterministic per-epoch collocation sampling (`seed = cfg.seed + epoch`).
- **Stage 2 (Chunked Full-Dataset L-BFGS):** `torch.optim.LBFGS` (`max_iter=500`, `history_size=50`, `strong_wolfe`) via `compute_chunked_full_batch_loss()` using independent sample-weighted `2,500`-point chunks over all `5,000` training observations and `5,000` fixed collocation points (`seed = cfg.seed + 10_000`).

### 6. Checkpointing and Reproducibility
- **Checkpoints (`checkpoints/fluid_flow/`, local only):** Periodic Adam checkpoints (`pinn_cylinder_epoch_{epoch}.pt`), post-update lowest-training-loss checkpoint (`pinn_cylinder_lowest_train_loss.pt`), and L-BFGS fine-tuned checkpoint (`pinn_cylinder_lbfgs_finetuned.pt`, omitting stale Adam optimizer state).
- **Reproducibility & Resume:** `_seed_everything()` seeds Python, NumPy, CPU, and CUDA RNGs; `_capture_rng_states()` / `_restore_rng_states()` support warm-start resume via `--resume` and `--lbfgs-only`.

### 7. Leakage-Free Evaluation
- **Temporal Split (`src/fluid_flow/sampler.py`, `src/fluid_flow/config.py`):** `DataConfig.reserved_eval_snapshots = (0, 50, 100, 150, 199)` reserves 5 snapshots exclusively for evaluation; `sample_training_points()` excludes them (`0%` temporal overlap).
- **Evaluator (`src/fluid_flow/evaluate.py`):** `evaluate_checkpoint()` restores `ModelConfig` and `PhysicsConfig` from checkpoint metadata (`ckpt["config"]`), mean-centers pressure per snapshot (`rel_l2_p_centered`), and saves 3×3 comparison plots.

### 8. Verified Performance Metrics
Tested on `NVIDIA GeForce RTX 4050 Laptop GPU` (6 GB VRAM), PyTorch `2.11.0+cu128`, Python `3.13.15`:

| Metric | Adam (`5,000` Epochs) | Chunked L-BFGS (`max_iter=500`) |
|---|---|---|
| Runtime | `734.01s` (`12m 14s`) | `125.51s` (`2m 06s`) |
| Peak GPU VRAM | `534.22 MB` | `267.47 MB` |
| Mean `rel_l2_u` (5 reserved snapshots) | `0.0651` (`6.51%`) | `0.0395` (`3.95%`) |
| Mean `rel_l2_v` (5 reserved snapshots) | `0.3094` (`30.94%`) | `0.1457` (`14.57%`) |
| Mean `rel_l2_p_centered` (5 reserved snapshots) | `0.3532` (`35.32%`) | `0.2499` (`24.99%`) |

- **Machine-Readable Metrics:** `results/fluid_flow/fluid_flow_metrics.json`
- **Automated Tests (`tests/test_fluid_flow.py`):** **24 passed** (including steady Poiseuille, unsteady 2D Taylor–Green vortex, 2D vorticity `ω_z = ∂v/∂x − ∂u/∂y` grid/PINN/scattered checks, uneven-chunk gradient equivalence, RNG save/restore, checkpoint/resume, and zero-overlap split tests).
- **Detailed Docs:** `docs/module4_training_results.md`, `docs/module4_code_walkthrough.md`, `docs/module4_review_cheatsheet.md`

### 9. Visualizations and React Dashboard
- **Showcase App (`showcase/`):** Standalone React + Vite + Tailwind CSS + Plotly.js + Lucide React dashboard with 7 top-navigation tabs (`Overview`, `Velocity`, `Pressure`, `Wake Dynamics`, `Training`, `Evaluation`, `Insights`), snapshot selectors (`0, 50, 100, 150, 199`), interactive vorticity heatmaps (`src/fluid_flow/vorticity.py` → `showcase/src/data/vorticityData.json`), fullscreen plot previews, and verified plots in `showcase/public/results/`.

### 10. PDF and CSV Export Features
- **PDF Report (`showcase/src/utils/exportReportPdf.js`):** **Download Project Report** button on `Overview` generates `AeroTwin_Module4_FluidFlow_Report.pdf` directly in the browser with `jsPDF` and `jspdf-autotable` (metrics, equations, tables, page numbers, and embedded plots).
- **CSV Export (`showcase/src/utils/exportMetricsCsv.js`):** **Download CSV** button on `Evaluation` exports `AeroTwin_Module4_Evaluation_Metrics.csv` with an Excel-compatible UTF-8 BOM.

### 11. How to Run Module 4
```powershell
# Run all 24 Module 4 tests
.\.venv\Scripts\python.exe -m pytest -v tests/test_fluid_flow.py

# Train Adam + chunked full-dataset L-BFGS
.\.venv\Scripts\python.exe -m src.fluid_flow.train --config configs/fluid_flow.yaml

# Run L-BFGS fine-tuning from a saved Adam checkpoint
.\.venv\Scripts\python.exe -m src.fluid_flow.train --config configs/fluid_flow.yaml --lbfgs-only --resume checkpoints/fluid_flow/pinn_cylinder_lowest_train_loss.pt

# Evaluate a checkpoint on a reserved snapshot (e.g., 100)
.\.venv\Scripts\python.exe -m src.fluid_flow.evaluate --config configs/fluid_flow.yaml --checkpoint checkpoints/fluid_flow/pinn_cylinder_lbfgs_finetuned.pt --snapshot 100

# Regenerate Wake Dynamics & Vorticity Explorer data JSON
.\.venv\Scripts\python.exe -m src.fluid_flow.vorticity

# Launch the standalone React showcase dashboard
cd showcase; npm run dev




---

## Module 3 – Digital Twin Dashboard (Piyush Kumar)

**Location:** `src/twin/`

### Overview

Module 3 implements an interactive Digital Twin Dashboard integrating a React + Vite frontend with a Python FastAPI backend. It supports model comparison, sensor monitoring, threshold-based alarms, loss analysis and 3D turbine blade temperature visualization.

### Backend (`src/twin/backend/`)

- `main.py` – FastAPI application and API endpoints.
- `comparison.py` – PINN and baseline model comparison.
- `monitoring.py` – Sensor monitoring.
- `alarms.py` – Threshold-based alarm detection.
- `loss_analysis.py` – Training loss analysis.
- `pinn_model.py` – PINN model implementation.
- `train_pinn.py` – PINN training workflow.
- `requirements.txt` – Backend dependencies.

### Frontend (`src/twin/frontend/`)

- `src/App.jsx` – Main dashboard interface.
- `src/Blade3D.jsx` – 3D turbine blade visualization.
- `src/index.css` – Dashboard styling.
- `src/main.jsx` – React entry point.
- `package.json` – Frontend dependencies and scripts.

### Key Features

1. Model Comparison – Compare PINN and baseline model performance.
2. Sensor Monitoring – Display sensor readings.
3. Threshold-Based Alarms – Identify abnormal readings.
4. Loss Analysis – Examine training loss components.
5. 3D Blade Visualization – Display blade geometry and temperature distribution.
6. FastAPI Integration – Connect frontend and backend.
7. PINN Training – Train the heat PINN and generate training history.

### How to Run Module 3

**1. Start the backend**

```bash
cd src/twin/backend
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

API documentation: `http://127.0.0.1:8000/docs`

**2. Start the frontend** (in a second terminal)

```bash
cd src/twin/frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

**3. Train the PINN**

From the repository root:

```bash
python -m src.twin.backend.train_pinn
```

**Note:** Demo sensor readings and simulated values must not be presented as real-world measurements or scientifically validated predictions.
