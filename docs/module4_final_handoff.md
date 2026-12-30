# AeroTwin Module 4 — Fluid Flow Final Handoff Guide

**Project:** AeroTwin (`ITS/DSML/1800`, Team Group 38)  
**Module:** Module 4 — Fluid Flow (2D Unsteady Cylinder Wake PINN)  
**Branch:** `intern-paresh` (PR #1 -> `main`, kept open for team-lead integration)  
**Hardware / Runtime:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), PyTorch `2.11.0+cu128`, Python `3.13.15`

---

## 1. Module 4 Objective and Scientific Approach

Module 4 implements a **data-assimilated downstream wake reconstruction** Physics-Informed Neural Network (PINN) for 2D unsteady incompressible flow past a circular cylinder at Reynolds number $\text{Re} = 100$.

Using sparse velocity observations $(u, v)$ from the downstream wake and the 2D incompressible Navier–Stokes equations as physics residuals, the network reconstructs both the velocity components $(u, v)$ and the **unsupervised pressure field** $p$ (unique up to an additive constant per snapshot).

> **Scope Clarification:** This module is a sparse-observation wake reconstruction PINN (`boundary = 0.0`, `initial = 0.0`), not a complete forward cylinder CFD solver.

---

## 2. Dataset Description and Preprocessing

- **Dataset File:** `data/raw/cylinder_nektar_wake.mat` (not committed to Git; `24,081,984` bytes)
- **Reference Source:** Raissi et al. (2019) PINNs benchmark (Nektar++ spectral/hp element simulation at $\text{Re} = 100$)
- **Verified Raw Schema (`src/fluid_flow/data_loader.py`):**
  - `X_star`: `(5000, 2)` — `100 × 50` uniform Cartesian wake grid ($x \in [1.0, 8.0]$, $y \in [-2.0, 2.0]$)
  - `t`: `(200, 1)` — $t \in [0.0, 19.9]$ with $\Delta t = 0.1$
  - `U_star`: `(5000, 2, 200)` — ground-truth $(u, v)$ velocity
  - `p_star`: `(5000, 200)` — ground-truth pressure $p$
- **Preprocessing:**
  - Flattened into `1,000,000` spatio-temporal points (`5,000 × 200`) in `float32` with zero `NaN`/`Inf` values.
  - Physical $(x, y, t)$ coordinates are normalized to $[-1, 1]^3$ inside the model's `forward()` pass while autograd derivatives remain in physical units.

---

## 3. PINN Architecture and Navier–Stokes Formulation

- **Model (`src/fluid_flow/model.py`):**
  - `CylinderPINN`: `8` hidden layers × `32` neurons per layer, `tanh` activations, `[-1, 1]^3` coordinate normalization.
  - Compact footprint tailored for 6 GB VRAM (`534.22 MB` peak during Adam; `267.47 MB` peak during chunked L-BFGS).
- **Streamfunction–Pressure Formulation (`src/fluid_flow/physics.py`, `formulation: "streamfunction"`):**
  - Network outputs $(\psi, p)$.
  - Velocities are derived via `torch.autograd.grad`:
    $$u = \frac{\partial \psi}{\partial y}, \qquad v = -\frac{\partial \psi}{\partial x}$$
  - Continuity ($r_c = \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0$) is satisfied identically by construction.
- **Navier–Stokes Momentum Residuals ($\text{Re} = 100$, $\lambda_1 = 1.0$, $\lambda_2 = \nu = 0.01$):**
  $$r_u = u_t + \lambda_1 (u u_x + v u_y) + p_x - \lambda_2 (u_{xx} + u_{yy}) = 0$$
  $$r_v = v_t + \lambda_1 (u v_x + v v_y) + p_y - \lambda_2 (v_{xx} + v_{yy}) = 0$$
- **Loss Function (`src/fluid_flow/losses.py`):**
  - `loss_total = 1.0 * loss_data(u, v) + 1.0 * loss_pde(r_u, r_v)`
  - `loss_weights.boundary = 0.0`, `loss_weights.initial = 0.0`
  - Pressure $p$ is completely unsupervised.

---

## 4. Adam and L-BFGS Training Workflow

Implemented in `src/fluid_flow/train.py` and configured in `configs/fluid_flow.yaml`:

1. **Stage 1 — Adam Optimization:**
   - `5,000` epochs, `lr = 0.001`, mini-batch size `2,500` drawn from `5,000` training observations and `5,000` collocation points.
   - Saves periodic checkpoints and tracks `pinn_cylinder_lowest_train_loss.pt` (epoch `4972`, lowest mini-batch loss `0.007234`, runtime `734.01s`, peak VRAM `534.22 MB`).
   - Supports `--resume` with Python, NumPy, PyTorch CPU, and CUDA RNG state restoration (reproducible warm-start).
2. **Stage 2 — Chunked Full-Dataset L-BFGS Fine-Tuning:**
   - Starts from `pinn_cylinder_lowest_train_loss.pt` (`--lbfgs-only --resume ...` supported).
   - `max_iter = 500`, `history_size = 50`, `line_search_fn = "strong_wolfe"`.
   - Evaluates all `5,000` training + `5,000` collocation points deterministically using sample-weighted chunked accumulation (`chunk_size = 2500`).
   - Saves `pinn_cylinder_lbfgs_finetuned.pt` without Adam optimizer state (final full-dataset loss `0.002324`, runtime `125.51s`, peak VRAM `267.47 MB`).

---

## 5. Leakage-Free Evaluation Methodology

Implemented in `src/fluid_flow/sampler.py` and `src/fluid_flow/evaluate.py`:

- **Temporal Hold-Out Split:** Snapshots `[0, 50, 100, 150, 199]` ($t \in \{0.0, 5.0, 10.0, 15.0, 19.9\}$) are strictly excluded from the training observation sampler (`0%` temporal overlap).
- **Checkpoint-Driven Restoration:** `evaluate.py` restores model architecture and physics settings from checkpoint metadata rather than blindly reading the current YAML config, with backward compatibility for legacy checkpoints.
- **Pressure Gauge Handling:** Predicted and ground-truth pressure fields are mean-centered independently per snapshot before computing relative $L_2$ error (`rel_l2_p_centered`).

---

## 6. Verified Evaluation Metrics and Performance Comparison

Source: `results/fluid_flow/fluid_flow_metrics.json`

### Overall Benchmark Comparison (Reserved Snapshots `[0, 50, 100, 150, 199]`)

| Metric | Adam (`5,000` Epochs) | Chunked L-BFGS (`max_iter=500`) |
|---|---|---|
| Runtime | `734.01s` | `125.51s` |
| Peak GPU VRAM | `534.22 MB` | `267.47 MB` |
| Mean `relative_l2_u` | `0.0651` | `0.0395` |
| Mean `relative_l2_v` | `0.3094` | `0.1457` |
| Mean `relative_l2_p_centered` | `0.3532` | `0.2499` |

### Per-Snapshot Reserved Evaluation Errors

| Snapshot | Time ($t$) | Adam $u$ | L-BFGS $u$ | Adam $v$ | L-BFGS $v$ | Adam $p_{\text{centered}}$ | L-BFGS $p_{\text{centered}}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `#0` | `0.0` | `0.0938` | `0.0742` | `0.6709` | `0.3370` | `0.5894` | `0.4982` |
| `#50` | `5.0` | `0.0510` | `0.0258` | `0.1573` | `0.0820` | `0.2858` | `0.1488` |
| `#100` | `10.0` | `0.0398` | `0.0277` | `0.1839` | `0.0777` | `0.2179` | `0.1773` |
| `#150` | `15.0` | `0.0490` | `0.0248` | `0.1927` | `0.0773` | `0.2556` | `0.1569` |
| `#199` | `19.9` | `0.0918` | `0.0450` | `0.3422` | `0.1544` | `0.4172` | `0.2684` |
| **Mean** | — | **`0.0651`** | **`0.0395`** | **`0.3094`** | **`0.1457`** | **`0.3532`** | **`0.2499`** |

---

## 7. Wake Dynamics and Vorticity Explorer

Implemented in `src/fluid_flow/vorticity.py` and `showcase/src/pages/WakeDynamics.jsx`:

- **Spanwise Vorticity Equation:**
  $$\omega_z(x, y, t) = \frac{\partial v}{\partial x} - \frac{\partial u}{\partial y}$$
- **Grid-Verified Reference Computation (`compute_vorticity_from_points`):**
  - Verifies whether `(x, y)` forms a regular Cartesian grid (`ux.size * uy.size == x_1d.size`) and sorts points via `np.lexsort((x, y))` before applying `np.gradient`, with a `scipy.interpolate.griddata` fallback for scattered points.
  - Verified `cylinder_nektar_wake.mat` `X_star` is a `100 × 50` uniform Cartesian grid.
- **PINN Autograd Computation (`compute_pinn_vorticity`):**
  - Computes exact $\omega_z = \partial v/\partial x - \partial u/\partial y$ via PyTorch automatic differentiation from `checkpoints/fluid_flow/pinn_cylinder_lbfgs_finetuned.pt`.
- **Verified Snapshot Vorticity Metrics (`showcase/src/data/vorticityData.json`):**
  - `#0 (t=0.0)`: Ref Max $|\omega_z| = 3.1676$, PINN Max $|\omega_z| = 2.9204$, Rel. $L_2 = 0.4068$
  - `#50 (t=5.0)`: Ref Max $|\omega_z| = 3.0672$, PINN Max $|\omega_z| = 2.6679$, Rel. $L_2 = 0.1981$
  - `#100 (t=10.0)`: Ref Max $|\omega_z| = 3.0300$, PINN Max $|\omega_z| = 2.5347$, Rel. $L_2 = 0.1927$
  - `#150 (t=15.0)`: Ref Max $|\omega_z| = 3.1658$, PINN Max $|\omega_z| = 2.6536$, Rel. $L_2 = 0.1838$
  - `#199 (t=19.9)`: Ref Max $|\omega_z| = 3.0885$, PINN Max $|\omega_z| = 2.2631$, Rel. $L_2 = 0.3289$

---

## 8. Dashboard Features and How to Launch the Frontend

The standalone React + Vite + Tailwind CSS + Plotly.js + Lucide React showcase lives in `showcase/` (no backend or API required).

- **7 Top-Navigation Tabs:**
  1. `Overview` — Project summary, physics specification, dataset specs, hardware/runtime info, and **Download Project Report** (PDF export via `showcase/src/utils/exportReportPdf.js`).
  2. `Velocity` — Snapshot selector (`0, 50, 100, 150, 199`), comparison plots, and temporal probe standard deviations.
  3. `Pressure` — Mean-centered unsupervised pressure reconstruction comparisons.
  4. `Wake Dynamics` — Interactive Plotly.js $\omega_z$ heatmaps (Reference CFD, PINN Autograd, Absolute Error $|\Delta\omega_z|$), snapshot selector, and peak $|\omega_z|$ temporal trend chart.
  5. `Training` — Adam milestone progression, chunked L-BFGS settings, runtime, and VRAM usage.
  6. `Evaluation` — Interactive Adam vs. L-BFGS error charts, per-snapshot table, and **Download CSV** (Excel-compatible UTF-8 BOM via `showcase/src/utils/exportMetricsCsv.js`).
  7. `Insights` — Interactive model comparison, physics formulation, dataset explorer, and limitations.

### Launch Commands

```powershell
cd C:\Users\pares\Desktop\AeroTwin\aerotwin-pinns-group38\showcase
npm install
npm run dev
```

---

## 9. Environment Setup and Exact Execution Commands

All Python commands run from `C:\Users\pares\Desktop\AeroTwin\aerotwin-pinns-group38`:

```powershell
# 1. Run full training (Adam 5,000 epochs + chunked full-dataset L-BFGS)
.\.venv\Scripts\python.exe -m src.fluid_flow.train --config configs/fluid_flow.yaml

# 2. Resume Adam training from a checkpoint
.\.venv\Scripts\python.exe -m src.fluid_flow.train --config configs/fluid_flow.yaml --resume checkpoints/fluid_flow/pinn_cylinder_lowest_train_loss.pt

# 3. Run L-BFGS fine-tuning from a saved Adam checkpoint
.\.venv\Scripts\python.exe -m src.fluid_flow.train --config configs/fluid_flow.yaml --lbfgs-only --resume checkpoints/fluid_flow/pinn_cylinder_lowest_train_loss.pt

# 4. Evaluate a checkpoint on a reserved snapshot (e.g., 100)
.\.venv\Scripts\python.exe -m src.fluid_flow.evaluate --config configs/fluid_flow.yaml --checkpoint checkpoints/fluid_flow/pinn_cylinder_lbfgs_finetuned.pt --snapshot 100

# 5. Regenerate Wake Dynamics & Vorticity Explorer data JSON
.\.venv\Scripts\python.exe -m src.fluid_flow.vorticity
```

---

## 10. Test and Production-Build Verification Commands

```powershell
# Python unit, physics, sampling, checkpointing, and vorticity tests (24 tests)
.\.venv\Scripts\python.exe -m pytest -v tests/test_fluid_flow.py

# Frontend production build
cd showcase
npm run build

# Git diff hygiene
cd ..
git diff --check
```

> **Note:** `showcase/src/data/projectData.json` (`tests.passed = 21`) reflects the pre-vorticity benchmark record; `tests/test_fluid_flow.py` currently executes **24** tests (including 3 analytical/PINN/scattered vorticity tests).

---

## 11. Expected Output Files and Artifact Locations

| Artifact | Location | Committed in Git? |
|---|---|---|
| Raw dataset | `data/raw/cylinder_nektar_wake.mat` | No (excluded) |
| Adam & L-BFGS checkpoints | `checkpoints/fluid_flow/*.pt` | No (excluded) |
| Comparison & probe PNGs | `results/fluid_flow/*.png` | No (excluded) |
| Machine-readable metrics JSON | `results/fluid_flow/fluid_flow_metrics.json` | Yes |
| Showcase static metrics & vorticity JSON | `showcase/src/data/projectData.json`, `showcase/src/data/vorticityData.json` | Yes |
| Showcase static plot copies | `showcase/public/results/*.png` | Yes |
| Module 4 docs | `docs/module4_training_results.md`, `docs/module4_code_walkthrough.md`, `docs/module4_review_cheatsheet.md`, `docs/module4_final_handoff.md` | Yes |

---

## 12. Known Scientific Limitations

1. **Downstream Wake Reconstruction Only:** Relies on sparse velocity observations (`boundary = 0.0`, `initial = 0.0`); it does not enforce cylinder no-slip, inlet/outlet boundaries, or $t = 0$ initial conditions.
2. **Temporal Edge Errors:** Reserved snapshots `#0` ($t=0.0$) and `#199` ($t=19.9$) show higher error than interior snapshots (`50, 100, 150`) because no explicit initial-condition loss is enforced.
3. **Per-Snapshot Pressure Gauge Centering:** Independent per-snapshot mean-centering removes constant offsets and masks any slow temporal gauge drift.
4. **CUDA Warm-Start Resume:** `torch.use_deterministic_algorithms(True)` is not enabled, so CUDA resume is a reproducible warm-start rather than bit-exact continuation.

---

## 13. Team Integration Requirements and Interface Compatibility

Inspection of `intern-paresh` shows only the shared baseline placeholders (`src/pinn_baseline.py` and `src/preprocess.py`) alongside Module 4 (`src/fluid_flow/`). No other team members' modules or a unified backend/orchestrator are merged into `intern-paresh` yet.

### Verified Contracts & Observed Mismatches

1. **Module Directory & Entry Points:**
   - **Current State:** `src/fluid_flow/` exposes `FluidFlowConfig` and `load_config` in `src/fluid_flow/__init__.py`, and CLI entry points (`python -m src.fluid_flow.train`, `evaluate`, `vorticity`).
   - **Potential Mismatch:** If the team lead's final integration expects a unified Python function signature (e.g., `run_inference(...)`) or a FastAPI endpoint, no API/router exists inside `src/fluid_flow/` (by design, Module 4 is standalone).
   - **Recommended Safe Adapter:** At integration time on `main`, add a thin wrapper module (outside `src/fluid_flow/` or as a dedicated `api.py` adapter) calling `load_config` and `evaluate_checkpoint` without altering `src/fluid_flow/` internals.
2. **Metric Naming Convention (snake_case vs. camelCase):**
   - **Current State:** `results/fluid_flow/fluid_flow_metrics.json` uses snake_case (`relative_l2_u`, `relative_l2_v`, `relative_l2_p_centered`), whereas `showcase/src/data/projectData.json` (`relL2U`, `relL2V`, `relL2P`) and `vorticityData.json` (`relL2Omega`) use camelCase.
   - **Recommendation:** Team integrations consuming backend Python outputs should read `results/fluid_flow/fluid_flow_metrics.json` (snake_case); React UI components read `showcase/src/data/*.json` (camelCase).
3. **Evaluation Metrics JSON Generation:**
   - **Current State:** `src/fluid_flow/evaluate.py` prints metrics to stdout and writes comparison PNGs; it does not automatically overwrite `results/fluid_flow/fluid_flow_metrics.json`.
   - **Recommendation:** Preserve `results/fluid_flow/fluid_flow_metrics.json` as the canonical exported benchmark artifact, or add a small export flag if automated CI re-benchmarking is added later.
4. **Excluded Binary Assets:**
   - `data/raw/cylinder_nektar_wake.mat` and `checkpoints/fluid_flow/*.pt` are not in Git. Any team member running Python inference or retraining must place the `.mat` dataset at `data/raw/cylinder_nektar_wake.mat` and either obtain the checkpoints or run `train.py`.

---

## 14. Final Submission Checklist

- [x] All Module 4 source files isolated under `src/fluid_flow/`, `configs/fluid_flow.yaml`, and `tests/test_fluid_flow.py`.
- [x] Leakage-free evaluation on reserved snapshots `[0, 50, 100, 150, 199]` completed and recorded in `results/fluid_flow/fluid_flow_metrics.json`.
- [x] Wake Dynamics & Vorticity Explorer (`src/fluid_flow/vorticity.py` + `showcase/src/pages/WakeDynamics.jsx`) implemented and verified.
- [x] PDF report export (`exportReportPdf.js`) and CSV export (`exportMetricsCsv.js`) verified.
- [x] All 24 pytest tests pass (`tests/test_fluid_flow.py`).
- [x] `showcase/` production build (`npm run build`) and multi-viewport Playwright checks pass.
- [x] `docs/module4_final_handoff.md` added without modifying other team members' files or merging PR #1.
