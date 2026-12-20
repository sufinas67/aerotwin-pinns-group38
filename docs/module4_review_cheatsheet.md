# AeroTwin Module 4: Fluid Flow PINN — Project Review Cheat Sheet

**Project:** AeroTwin (`ITS/DSML/1800`, Team Group 38)
**Module:** Module 4 — Fluid Flow (2D Cylinder Wake Reconstruction)
**Branch:** `intern-paresh`

---

## 1. Project Objective (In Simple Words)
Module 4 uses a **Physics-Informed Neural Network (PINN)** to reconstruct the unsteady 2D fluid flow behind a circular cylinder at Reynolds number $Re = 100$. Given only sparse velocity measurements $(u, v)$ in the downstream wake, the model learns both the velocity field $(u, v)$ and the **unsupervised pressure field** $p$ (up to a constant) while obeying the 2D incompressible Navier–Stokes equations.

> **Important Scope Note:** This is a **data-assimilated downstream wake reconstruction** PINN, not a complete forward cylinder CFD solver from boundary conditions alone.

---

## 2. What Is a PINN and Why Use It?
- **What it is:** A neural network trained with a **physics loss** in addition to a **data loss**. Using PyTorch automatic differentiation (`torch.autograd.grad`), we compute exact spatial and temporal derivatives of the network outputs and penalize any violation of the governing PDEs.
- **Why use it here:**
  - **Mesh-free:** Evaluates smoothly at any $(x, y, t)$ point in the wake domain.
  - **Unsupervised pressure recovery:** Even though pressure $p$ is not in `loss_data`, the momentum PDEs link $\nabla p$ to $(u, v)$, allowing the network to recover pressure patterns from velocity data + physics.

---

## 3. Navier–Stokes Equations Used in Module 4
For dimensionless 2D incompressible flow at $Re = 100$ ($\lambda_1 = 1.0$, $\lambda_2 = \nu = 1/Re = 0.01$):
- **Continuity (mass conservation):**
  $$r_c = \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0$$
- **$x$-Momentum:**
  $$r_u = \frac{\partial u}{\partial t} + \lambda_1\left(u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y}\right) + \frac{\partial p}{\partial x} - \lambda_2\left(\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2}\right) = 0$$
- **$y$-Momentum:**
  $$r_v = \frac{\partial v}{\partial t} + \lambda_1\left(u\frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y}\right) + \frac{\partial p}{\partial y} - \lambda_2\left(\frac{\partial^2 v}{\partial x^2} + \frac{\partial^2 v}{\partial y^2}\right) = 0$$

**Streamfunction Trick (`formulation: "streamfunction"`):**
The network outputs $(\psi, p)$ and computes $u = \frac{\partial \psi}{\partial y}$ and $v = -\frac{\partial \psi}{\partial x}$. Because $\psi_{yx} - \psi_{xy} = 0$, continuity $r_c = 0$ is satisfied **identically**.

---

## 4. Dataset Details & Preprocessing
- **File:** `data/raw/cylinder_nektar_wake.mat` (`24,081,984` bytes; Raissi et al., 2019 Nektar++ $Re=100$ benchmark).
- **Raw Variables:** `X_star (5000, 2)`, `t (200, 1)`, `U_star (5000, 2, 200)`, `p_star (5000, 200)`.
- **Domain:** $x \in [1.0, 8.0]$, $y \in [-2.0, 2.0]$, $t \in [0.0, 19.9]$ ($\Delta t = 0.1$).
- **Preprocessing (`load_cylinder_wake_mat` in `src/fluid_flow/data_loader.py`):**
  - Validates required keys and array shapes.
  - Casts to `float32` and tiles/flattens to `1,000,000` spatio-temporal rows (`N * T`).
  - Verifies zero `NaN`/`Inf` values.

---

## 5. Model Architecture & Hyperparameters (`configs/fluid_flow.yaml`)
- **Network (`CylinderPINN`):** `8` hidden layers $\times$ `32` neurons, `tanh` activation, Xavier normal weights, zero biases.
- **Coordinate Normalization:** Inputs $(x, y, t)$ are scaled to $[-1, 1]^3$ inside `forward()`, while autograd differentiates w.r.t. physical $(x, y, t)$.
- **Sampling:** `5,000` sparse training observations + `5,000` stratified collocation points (`batch_size = 2500`).
- **Loss Weights:** `data = 1.0`, `pde = 1.0`, `boundary = 0.0`, `initial = 0.0`.
- **Hardware:** `NVIDIA GeForce RTX 4050 Laptop GPU` (6 GB VRAM), PyTorch `2.11.0+cu128`, Python `3.13.15`.

---

## 6. Adam vs. L-BFGS Training Comparison

| Aspect | Stage 1: Adam | Stage 2: Chunked L-BFGS |
|---|---|---|
| **Role** | Broad exploration, escapes steady-wake plateau | Second-order curvature refinement |
| **Settings** | `5,000` epochs, `lr = 0.001`, `batch_size = 2500` | `max_iter = 500`, `history_size = 50`, `strong_wolfe` |
| **Data Scope** | Random 2,500-point mini-batches per epoch | All `5,000` training + `5,000` collocation pts (2,500 chunks) |
| **Runtime (RTX 4050)** | `734.01s` (`12m 14s`) | `125.51s` (`2m 06s`) |
| **Peak VRAM** | `534.22 MB` | `267.47 MB` |
| **Training Loss** | `0.007234` lowest mini-batch (epoch `4972`) | `0.002324` final full-dataset |

*(Note: Training losses are not directly comparable because Adam uses 2,500-point mini-batches while L-BFGS uses the full 5,000-point dataset; reserved-snapshot evaluation metrics below are directly comparable.)*

---

## 7. Leakage-Free Evaluation Explanation
- `DataConfig.reserved_eval_snapshots = (0, 50, 100, 150, 199)` reserves 5 snapshots across $t \in [0.0, 19.9]$ exclusively for evaluation.
- `sample_training_points()` computes `time_idx = all_indices % dataset.n_time` and excludes all rows from those 5 snapshots before sampling `5,000` training points.
- Result: **0% temporal overlap** between training data and evaluated snapshots.
- `evaluate_checkpoint()` restores `ModelConfig` and `PhysicsConfig` from `ckpt["config"]` (with legacy fallback) and validates `batch_size` and `snapshot_index`.

---

## 8. Actual Verified Results & Limitations

### Mean Relative $L_2$ Errors Across Reserved Snapshots `(0, 50, 100, 150, 199)`
- **$u$-velocity:** `0.0651` (Adam) → **`0.0395`** (L-BFGS)
- **$v$-velocity:** `0.3094` (Adam) → **`0.1457`** (L-BFGS)
- **Pressure $p$ (per-snapshot mean-centered):** `0.3532` (Adam) → **`0.2499`** (L-BFGS)
- **Interior snapshot accuracy (L-BFGS, snapshots `50, 100, 150`):** `u` `2.48%–2.77%`, `v` `7.73%–8.20%`, `p` `14.88%–17.73%`.
- **Unit & Physics Tests:** `.venv\Scripts\python.exe -m pytest -v tests/test_fluid_flow.py` → **21 passed in 19.56s**.

### Scientific Limitations
1. **Wake reconstruction only:** Requires sparse wake velocity observations (`boundary = 0.0`, `initial = 0.0`); not a forward CFD solver.
2. **Temporal edge errors:** Snapshots `0` (`v = 33.70%`) and `199` (`v = 15.44%`) have higher error than interior snapshots because no $t=0$ IC is enforced.
3. **Per-snapshot pressure centering:** Removes a constant offset per snapshot (`p - p.mean()`), which masks any slow temporal drift in the pressure gauge.
4. **CUDA warm-start resume:** `torch.use_deterministic_algorithms(True)` is not enabled, so CUDA resume is a reproducible warm-start rather than bit-exact continuation.

---

## 9. Important Files & Functions

| File | Key Symbols & Role |
|---|---|
| `configs/fluid_flow.yaml` | Hyperparameters, domain bounds, Reynolds number, loss weights |
| `src/fluid_flow/config.py` | `FluidFlowConfig`, `load_config()`, `resolve_device()` |
| `src/fluid_flow/data_loader.py` | `CylinderWakeDataset`, `load_cylinder_wake_mat()`, `inspect_dataset()` |
| `src/fluid_flow/sampler.py` | `sample_training_points()` (leakage-free), `sample_collocation_points()` |
| `src/fluid_flow/model.py` | `CylinderPINN` (8×32 MLP + `[-1, 1]^3` coordinate normalization) |
| `src/fluid_flow/physics.py` | `_grad()`, `predict_velocity_and_pressure()`, `compute_navier_stokes_residuals()` |
| `src/fluid_flow/losses.py` | `compute_data_loss()`, `compute_pde_loss()`, `compute_total_loss()` |
| `src/fluid_flow/train.py` | `train_pinn()`, `compute_chunked_full_batch_loss()`, `--resume`, `--lbfgs-only` |
| `src/fluid_flow/evaluate.py` | `evaluate_checkpoint()`, `_resolve_model_and_physics()`, 3×3 PNG plots |
| `tests/test_fluid_flow.py` | 21 tests (Poiseuille, Taylor–Green, chunked grads, RNG, resume, leakage split) |

---

## 10. 20 Short Viva Questions & Accurate Answers

1. **What is Module 4's goal?** Reconstruct 2D unsteady wake velocity $(u, v)$ and unsupervised pressure $p$ behind a cylinder at $Re = 100$ using a PINN.
2. **Is this a complete forward CFD solver?** No; it is a data-assimilated wake reconstruction PINN using sparse velocity data (`boundary = 0.0`, `initial = 0.0`).
3. **What dataset did you use?** `cylinder_nektar_wake.mat` (`5,000` spatial points $\times$ `200` snapshots = `1,000,000` points).
4. **What are the domain bounds?** $x \in [1.0, 8.0]$, $y \in [-2.0, 2.0]$, $t \in [0.0, 19.9]$ ($\Delta t = 0.1$), strictly downstream of the cylinder.
5. **What is the neural network architecture?** An 8-hidden-layer MLP with 32 neurons per layer and `tanh` activations (`CylinderPINN`).
6. **Why normalize inputs inside `forward()`?** It scales $(x, y, t)$ to `[-1, 1]^3` for stable `tanh` training while keeping autograd derivatives in physical units.
7. **Why use streamfunction $\psi$?** Setting $u = \psi_y$ and $v = -\psi_x$ satisfies continuity ($u_x + v_y = 0$) identically.
8. **Does the model also support primitive $(u, v, p)$ outputs?** Yes, via `formulation: "primitive"` in `configs/fluid_flow.yaml`, which adds `MSE(r_c)` to `loss_pde`.
9. **How is pressure $p$ learned without pressure labels?** Through $\nabla p = (p_x, p_y)$ inside the $x$- and $y$-momentum PDE residuals.
10. **Why mean-center pressure during evaluation?** Incompressible Navier–Stokes defines pressure only up to an additive constant.
11. **Why use Adam followed by L-BFGS?** Adam escapes the early steady-wake plateau (~epoch 3,000–3,500), and L-BFGS uses second-order curvature to cut `v` error from `30.94%` to `14.57%`.
12. **How does L-BFGS fit 5,000 data + 5,000 collocation points in 6 GB VRAM?** `compute_chunked_full_batch_loss()` splits them into `2,500`-point chunks weighted by `chunk_size / total_samples`, using only `267.47 MB` peak VRAM.
13. **Why weight chunks by `chunk_size / total_samples` instead of `1 / n_chunks`?** When sample counts aren't divisible by `chunk_size`, `chunk_size / total_samples` gives exact full-batch gradient equivalence.
14. **How do you prevent data leakage?** `reserved_eval_snapshots = (0, 50, 100, 150, 199)` are excluded from `sample_training_points()` via `all_indices % n_time`.
15. **Why are errors higher at `t = 0.0` and `t = 19.9`?** They are temporal boundary snapshots and no explicit $t=0$ initial condition loss is enforced.
16. **What does `pinn_cylinder_lowest_train_loss.pt` track?** The lowest post-update mini-batch training loss (`0.007234` at epoch `4972`), not a validation score.
17. **Why omit `optimizer_state_dict` after L-BFGS?** Stale Adam momentum buffers do not match L-BFGS-updated weights.
18. **How does `evaluate_checkpoint` handle config changes?** It restores `ModelConfig` and `PhysicsConfig` from `ckpt["config"]` first, falling back to YAML only for legacy checkpoints.
19. **How did you test unsteady and nonlinear PDE terms?** With an analytical 2D decaying Taylor–Green vortex test in `float64` (`atol = 1e-12`).
20. **How many automated tests pass?** All `21` tests in `tests/test_fluid_flow.py` pass (`19.56s`).
