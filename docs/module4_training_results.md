# AeroTwin — Module 4: Fluid Flow (2D Cylinder Wake PINN) Results

**Project:** AeroTwin (`ITS/DSML/1800`, Team Group 38)  
**Module:** Module 4 — Fluid Flow (2D Flow Past a Cylinder)  
**Branch:** `intern-paresh`

---

## 1. Introduction
Module 4 implements a **data-assimilated downstream wake reconstruction** Physics-Informed Neural Network (PINN) for 2D unsteady incompressible flow behind a circular cylinder at Reynolds number $Re = 100$. Rather than solving a complete forward cylinder CFD boundary-value problem from scratch, the model reconstructs the velocity field $(u, v)$ and unsupervised pressure field $p$ (up to an additive constant) in the downstream wake using sparse velocity observations $(u, v)$ combined with the 2D Navier–Stokes governing equations.

---

## 2. PyTorch & CUDA GPU Setup
- **Virtual Environment:** `.venv/` (Python `3.13.15`)
- **Deep Learning Framework:** PyTorch `2.11.0+cu128`
- **GPU:** `NVIDIA GeForce RTX 4050 Laptop GPU` (6,141 MB VRAM, Driver `621.40`, CUDA `13.5`)
- **Key Libraries:** `numpy 2.5.5`, `scipy 1.18.1`, `matplotlib 3.11.2`, `pandas 3.1.2`, `pyyaml 6.0.4`, `tqdm 4.70.1`, `pytest 9.2.0`

---

## 3. Cylinder Wake Dataset Details
- **File:** `data/raw/cylinder_nektar_wake.mat` (`24,081,984` bytes, Raissi et al., 2019 `PINNs` benchmark)
- **Variables & Shapes:**
  - `X_star`: `(5000, 2)` (`float64`) — spatial coordinates $(x, y)$
  - `t`: `(200, 1)` (`float64`) — time snapshots ($\Delta t = 0.1$)
  - `U_star`: `(5000, 2, 200)` (`float64`) — velocity components $(u, v)$
  - `p_star`: `(5000, 200)` (`float64`) — reference pressure $p$
- **Total Spatio-Temporal Points:** `1,000,000` (`5,000` spatial $\times$ `200` time steps), `0` NaN/Inf values.
- **Domain & Field Ranges (`float32`):**
  - $x \in [1.0, 8.0]$, $y \in [-2.0, 2.0]$, $t \in [0.0, 19.9]$
  - $u \in [-0.2403, 1.3226]$ (mean `0.8602`, std `0.2837`)
  - $v \in [-0.6241, 0.6234]$ (mean `0.0043`, std `0.2741`)
  - $p \in [-0.5365, 0.0725]$ (mean `-0.0822`, std `0.1027`)

---

## 4. PINN Model & Navier–Stokes Implementation
- **Architecture (`src/fluid_flow/model.py`):** `CylinderPINN` MLP with `8` hidden layers $\times$ `32` units, `tanh` activation, Xavier normal initialization, and built-in $[-1, 1]^3$ input normalization.
- **Formulation (`src/fluid_flow/physics.py`):** `streamfunction` mode outputs $(\psi, p)$ and computes $u = \frac{\partial \psi}{\partial y}$ and $v = -\frac{\partial \psi}{\partial x}$ via `torch.autograd.grad`, satisfying continuity ($\frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0$) identically.
- **Governing PDEs ($Re = 100.0$, $\lambda_1 = 1.0$, $\lambda_2 = \nu = 0.01$):**
  $$r_u = u_t + \lambda_1(u u_x + v u_y) + p_x - \lambda_2(u_{xx} + u_{yy}) = 0$$
  $$r_v = v_t + \lambda_1(u v_x + v v_y) + p_y - \lambda_2(v_{xx} + v_{yy}) = 0$$
- **Loss & Sampling (`src/fluid_flow/losses.py`, `src/fluid_flow/sampler.py`):**
  - `loss_total = loss_data + loss_pde`, where `loss_data = MSE(u) + MSE(v)` (pressure is unsupervised) and `loss_pde = MSE(r_u) + MSE(r_v)`.
  - Configured loss weights: `data = 1.0`, `pde = 1.0`, `boundary = 0.0`, `initial = 0.0`.
  - **Boundary & Initial Conditions:** Cylinder no-slip, inlet/outlet boundary conditions, and $t = 0$ initial conditions are **not** enforced during the reported training runs (`boundary` and `initial` weights are `0.0`).
  - `5,000` uniformly sampled training points and stratified collocation points (`batch_size = 2500` per step).

---

## 5. Adam Training Results (5,000 Epochs)
- **Settings:** `lr = 0.001`, `epochs = 5000`, `batch_size = 2500` (random 2,500-point mini-batches drawn from all 5,000 training observations + resampled 2,500 collocation points per epoch)
- **Runtime & Memory:** `11m 21s` on RTX 4050 GPU; peak GPU memory `276.46 MB`
- **Loss Progression:**
  - Epoch `1`: `total = 0.904838` | `data = 0.893183` | `pde = 0.011655`
  - Epoch `1000`: `total = 0.096359` | `data = 0.095401` | `pde = 0.000959`
  - Epoch `2000`: `total = 0.092157` | `data = 0.090679` | `pde = 0.001478`
  - Epoch `3000`: `total = 0.092818` | `data = 0.091255` | `pde = 0.001563`
  - Epoch `3500`: `total = 0.018069` | `data = 0.013830` | `pde = 0.004239` *(escaped steady-wake plateau)*
  - Epoch `4000`: `total = 0.010621` | `data = 0.007499` | `pde = 0.003121`
  - Epoch `5000`: `total = 0.005811` | `data = 0.004054` | `pde = 0.001757`
- **Temporal Variation (`results/fluid_flow/temporal_probes.png` — Adam 5,000-epoch checkpoint, not L-BFGS):**
  - Near wake `(1.99, -0.04)`: `std_t(u)` `0.0599` vs `0.0904` (true); `std_t(v)` `0.3617` vs `0.4061` (true)
  - Mid wake `(3.47, 0.53)`: `std_t(u)` `0.2236` vs `0.2252` (true); `std_t(v)` `0.3519` vs `0.3682` (true)
  - Far wake `(6.02, -0.04)`: `std_t(u)` `0.0524` vs `0.0571` (true); `std_t(v)` `0.3910` vs `0.4031` (true)

---

## 6. L-BFGS Fine-Tuning Results
- **Base Checkpoint:** `checkpoints/fluid_flow/pinn_cylinder_best_adam.pt` (Epoch `5000`)
- **Settings:** `torch.optim.LBFGS(max_iter=500, history_size=50, line_search_fn="strong_wolfe")` on a fixed subset of the first `2,500` training observations and a fixed `2,500`-point collocation batch
- **Runtime & Memory:** `1m 33s` (`533` closure evaluations); peak GPU memory `279.62 MB`; `0` NaNs/Infs
- **Loss Progression:**
  - Eval `1`: `total = 0.005552` | `data = 0.003696` | `pde = 0.001856`
  - Eval `250`: `total = 0.002618` | `data = 0.001565` | `pde = 0.001053`
  - Eval `500`: `total = 0.001652` | `data = 0.000917` | `pde = 0.000735`
  - Final (Eval `533`): `total = 0.001579` | `data = 0.000871` | `pde = 0.000708`

---

## 7. Adam vs. L-BFGS Comparison

> **Note:** Adam and L-BFGS final losses are not directly comparable because Adam trained on random 2,500-point mini-batches across all 5,000 observations, whereas L-BFGS optimized a fixed subset of the first 2,500 observations and a fixed 2,500-point collocation batch.

| Metric | Adam (5,000 Epochs) | L-BFGS (533 Evals) | Improvement |
|---|---|---|---|
| Final `loss_total` | `0.005811` | `0.001579` | Not directly comparable (different training batches) |
| Final `loss_data` | `0.004054` | `0.000871` | Not directly comparable (different training batches) |
| Final `loss_pde` | `0.001757` | `0.000708` | Not directly comparable (different training batches) |
| Mean `rel_l2_u` (5 snapshots) | `0.0520` (`5.20%`) | `0.0316` (`3.16%`) | -2.04 pts |
| Mean `rel_l2_v` (5 snapshots) | `0.2934` (`29.34%`) | `0.1407` (`14.07%`) | -15.27 pts |
| Mean `rel_l2_p_centered` (5 snapshots) | `0.3049` (`30.49%`) | `0.1819` (`18.19%`) | -12.30 pts |

---

## 8. Five-Snapshot Evaluation Results

> **Evaluation Notes:**
> - Pressure errors (`rel_l2_p_centered`) are mean-centered independently for each evaluated snapshot, which removes snapshot-wise constant pressure offsets.
> - Because the same five snapshots (`0, 50, 100, 150, 199`) were used during checkpoint selection and ~0.5% of points overlap with the 5,000 training samples, this five-snapshot evaluation is not a strictly held-out generalization benchmark.

| Snapshot | Time $t$ | `rel_l2_u` (Adam → L-BFGS) | `rel_l2_v` (Adam → L-BFGS) | `rel_l2_p_centered` (Adam → L-BFGS) |
|---|---|---|---|---|
| `0` | `0.0` | `0.0840` → `0.0561` | `0.7158` → `0.3757` | `0.4656` → `0.3341` |
| `50` | `5.0` | `0.0412` → `0.0211` | `0.1552` → `0.0549` | `0.2291` → `0.1264` |
| `100` | `10.0` | `0.0347` → `0.0211` | `0.1646` → `0.0640` | `0.2004` → `0.1123` |
| `150` | `15.0` | `0.0378` → `0.0238` | `0.1605` → `0.0678` | `0.2265` → `0.1196` |
| `199` | `19.9` | `0.0625` → `0.0358` | `0.2709` → `0.1409` | `0.4028` → `0.2171` |

---

## 9. Unit & Physics Tests
Command: `.venv\Scripts\python.exe -m pytest -v tests/test_fluid_flow.py`  
Result: **7 passed in 3.33s**
- `test_load_config` — PASSED
- `test_data_loader_synthetic_mat` — PASSED
- `test_data_loader_missing_file` — PASSED
- `test_samplers_shapes_and_bounds` — PASSED
- `test_streamfunction_continuity_is_exact` — PASSED
- `test_navier_stokes_exact_analytical_poiseuille` — PASSED
- `test_loss_backward_step_on_available_device` — PASSED

---

## 10. Generated Plots & Checkpoints (Local Only, Uncommitted)
- **Checkpoints (`checkpoints/fluid_flow/`):**
  - `pinn_cylinder_adam_1000.pt`, `pinn_cylinder_adam_2000.pt`, `pinn_cylinder_adam_3000.pt`, `pinn_cylinder_adam_4000.pt`, `pinn_cylinder_adam_5000.pt`
  - `pinn_cylinder_best_adam.pt` (Epoch `5000`)
  - `pinn_cylinder_lbfgs.pt` (L-BFGS fine-tuned model)
- **Plots (`results/fluid_flow/`):**
  - `wake_snapshot_0_comparison.png`
  - `wake_snapshot_50_comparison.png`
  - `wake_snapshot_100_comparison.png`
  - `wake_snapshot_150_comparison.png`
  - `wake_snapshot_199_comparison.png`
  - `temporal_probes.png` *(generated from `pinn_cylinder_best_adam.pt`)*

---

## 11. Known Limitations and Future Work
- **Reproducibility in `train.py`:** `src/fluid_flow/train.py` currently runs Adam and L-BFGS in a single script saving `pinn_cylinder.pt`, whereas `pinn_cylinder_best_adam.pt` and `pinn_cylinder_lbfgs.pt` were produced via controlled checkpointed runs; adding `--resume-lbfgs`, periodic best-checkpoint saving, and seeded collocation sampling to `train.py` is planned.
- **Boundary & Initial Conditions:** Extending the domain upstream to include cylinder no-slip, inlet/outlet BCs, and $t = 0$ ICs with non-zero `boundary` and `initial` loss weights is needed to reduce edge errors at $t = 0.0$ and $t = 19.9$.
- **L-BFGS Full-Batch & Held-Out Evaluation:** Running L-BFGS on all 5,000 observations, regenerating `temporal_probes.png` for the L-BFGS model, evaluating on unseen snapshots (e.g., `25, 75, 125, 175`) with global pressure centering, and adding an unsteady analytical PDE test (e.g., Taylor–Green vortex) to `tests/test_fluid_flow.py` remain for final submission.
