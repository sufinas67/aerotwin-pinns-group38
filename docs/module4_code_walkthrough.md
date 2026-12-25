# AeroTwin Module 4: Fluid Flow PINN — Code Walkthrough & Review Guide

This guide explains how **Module 4 (2D Flow Past a Cylinder)** works in plain English, based directly on the actual code in `src/fluid_flow/`, `configs/fluid_flow.yaml`, and `tests/test_fluid_flow.py`.

---

## 1. Overall Project Structure & Execution Flow

### Folder Layout (Module 4)
```text
aerotwin-pinns-group38/
├── configs/
│   └── fluid_flow.yaml          # All hyperparameters, domain bounds, and physics settings
├── data/raw/
│   └── cylinder_nektar_wake.mat # Reference CFD dataset (5,000 points × 200 snapshots)
├── src/fluid_flow/
│   ├── __init__.py              # Package exports (FluidFlowConfig, load_config)
│   ├── config.py                # Dataclasses + YAML loader + CUDA/CPU device resolver
│   ├── data_loader.py           # Loads & validates .mat file, flattens to (N*T, 1) float32
│   ├── sampler.py               # Samples training points (excluding reserved snapshots) & collocation points
│   ├── model.py                 # CylinderPINN neural network (8×32 MLP + input normalization)
│   ├── physics.py               # Autograd derivatives + 2D Navier–Stokes PDE residuals
│   ├── losses.py                # Data loss (u, v) + PDE residual loss (r_u, r_v)
│   ├── train.py                 # Adam + chunked full-dataset L-BFGS + checkpoint/resume
│   └── evaluate.py              # Evaluates checkpoints & saves 3×3 comparison plots
├── tests/
│   └── test_fluid_flow.py       # 21 automated pytest checks
├── checkpoints/fluid_flow/      # Saved .pt model weights (not committed to Git)
└── results/fluid_flow/          # Generated .png contour plots (not committed to Git)
```

### How Data Flows End-to-End
1. **Load config (`config.py`):** Reads `configs/fluid_flow.yaml` into typed dataclasses (`FluidFlowConfig`).
2. **Load dataset (`data_loader.py`):** Reads `cylinder_nektar_wake.mat`, checks shapes and NaN/Inf values, and flattens `(5000, 200)` into `1,000,000` `(x, y, t, u, v, p)` rows.
3. **Sample points (`sampler.py`):**
   - Picks `5,000` training observations `(x, y, t, u, v)` **excluding** reserved evaluation snapshots `(0, 50, 100, 150, 199)`.
   - Generates interior collocation points `(x, y, t)` with `requires_grad=True` for the PDE residuals.
4. **Train (`train.py`):**
   - **Stage 1 (Adam):** Trains `5,000` epochs on `2,500`-point mini-batches, saving periodic checkpoints and `pinn_cylinder_lowest_train_loss.pt`.
   - **Stage 2 (L-BFGS):** Fine-tunes on all `5,000` training points + `5,000` collocation points using memory-safe `2,500`-point chunks.
5. **Evaluate (`evaluate.py`):** Loads a checkpoint (restoring its architecture from checkpoint metadata), computes relative $L_2$ errors on a reserved snapshot, and saves a 3×3 comparison plot.

---

## 2. Purpose of Each File in `src/fluid_flow/`

- **`__init__.py`:** Exposes `FluidFlowConfig` and `load_config` when importing `src.fluid_flow`.
- **`config.py`:** Defines frozen dataclasses (`DataConfig`, `PhysicsConfig`, `DomainConfig`, `ModelConfig`, `TrainingConfig`, `LossWeightsConfig`, `FluidFlowConfig`), `load_config()`, and `resolve_device()` (picks `"cuda"` if available in `"auto"` mode).
- **`data_loader.py`:** Defines `CylinderWakeDataset`, `_validate_mat_structure()`, `load_cylinder_wake_mat()`, `inspect_dataset()`, and `to_device_tensors()`.
- **`sampler.py`:**
  - `sample_training_points()`: Uniformly picks sparse `(x, y, t, u, v)` points while filtering out `excluded_time_indices`.
  - `sample_collocation_points()`: Uses stratified Latin-Hypercube-style sampling across `[x_min, x_max] × [y_min, y_max] × [t_min, t_max]` with `requires_grad=True`.
  - `sample_cylinder_boundary_points()`: Helper to sample no-slip `(u=0, v=0)` points on a circle of radius `0.5` (available for future full-domain extensions; not used during wake reconstruction).
- **`model.py`:** Defines `CylinderPINN` (PyTorch `nn.Module`) and `SinActivation`. Normalizes `(x, y, t)` to `[-1, 1]^3` before passing through an 8-layer MLP.
- **`physics.py`:** Defines `_grad()`, `predict_velocity_and_pressure()`, and `compute_navier_stokes_residuals()`, returning a `NavierStokesFields(u, v, p, r_u, r_v, r_c)` dataclass.
- **`losses.py`:** Defines `compute_data_loss()`, `compute_pde_loss()`, and `compute_total_loss()`.
- **`train.py`:** Implements `_seed_everything()`, `_capture_rng_states()`, `_restore_rng_states()`, `_save_checkpoint()`, `compute_chunked_full_batch_loss()`, `train_pinn()`, and the CLI (`--config`, `--resume`, `--lbfgs-only`).
- **`evaluate.py`:** Uses headless `matplotlib.use("Agg")`, restores model/physics config via `_resolve_model_and_physics()`, evaluates `rel_l2_u`, `rel_l2_v`, and mean-centered `rel_l2_p_centered`, and plots Ground Truth vs. Predicted vs. |Error|.

---

## 3. How the Cylinder Wake Dataset Is Loaded & Processed

`cylinder_nektar_wake.mat` comes from a Nektar++ CFD simulation at $Re = 100$ (Raissi et al., 2019). It contains 4 variables:
- `X_star`: `(5000, 2)` — $(x, y)$ coordinates in the downstream wake ($x \in [1.0, 8.0]$, $y \in [-2.0, 2.0]$).
- `t`: `(200, 1)` — time steps from `0.0` to `19.9` ($\Delta t = 0.1$).
- `U_star`: `(5000, 2, 200)` — velocity components $(u, v)$ over space and time.
- `p_star`: `(5000, 200)` — reference pressure $p$.

Inside `load_cylinder_wake_mat()`:
1. `_validate_mat_structure()` checks that all 4 keys exist and match `(N, 2)`, `(T, 1)`, `(N, 2, T)`, `(N, T)`.
2. Everything is cast to `float32` for GPU efficiency.
3. `np.tile()` expands `X_star` across `T=200` snapshots and `t` across `N=5000` points, then `.reshape(-1, 1)` flattens them into `1,000,000` rows in row-major order (so row `flat_idx` has time index `flat_idx % 200`).
4. `np.all(np.isfinite(...))` ensures there are zero `NaN` or `Inf` values.

---

## 4. PINN Architecture & Navier–Stokes Equations

### Neural Network (`CylinderPINN` in `model.py`)
- **Inputs:** Physical coordinates `(x, y, t)` of shape `(batch, 3)`.
- **Normalization:** Inside `forward()`, coordinates are scaled to `[-1, 1]^3` using `2.0 * (coords - lb) / (ub - lb) - 1.0`. Because this scaling happens inside `forward()`, PyTorch autograd still computes derivatives with respect to **physical** `(x, y, t)` units.
- **Hidden Layers:** `8` linear layers with `32` neurons each, Xavier normal weight initialization, zero bias initialization, and `tanh` activations.
- **Outputs:**
  - In `"streamfunction"` mode (default): outputs `2` values: streamfunction $\psi$ and pressure $p$.
  - In `"primitive"` mode: outputs `3` values directly: $(u, v, p)$.

### Physics Equations (`physics.py`)
In `"streamfunction"` mode, velocities are computed from $\psi$ using autograd:
$$u = \frac{\partial \psi}{\partial y}, \qquad v = -\frac{\partial \psi}{\partial x}$$
Because $\frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = \frac{\partial^2 \psi}{\partial x \partial y} - \frac{\partial^2 \psi}{\partial y \partial x} = 0$, **mass conservation (continuity) is satisfied automatically**.

For $Re = 100$ ($\lambda_1 = 1.0$, $\lambda_2 = \nu = 0.01$), `compute_navier_stokes_residuals()` computes:
- **Continuity:** $r_c = u_x + v_y$
- **$x$-Momentum:** $r_u = u_t + \lambda_1 (u u_x + v u_y) + p_x - \lambda_2 (u_{xx} + u_{yy})$
- **$y$-Momentum:** $r_v = v_t + \lambda_1 (u v_x + v v_y) + p_y - \lambda_2 (v_{xx} + v_{yy})$

### Loss Function (`losses.py`)
- `loss_data = MSE(u_pred, u_true) + MSE(v_pred, v_true)` (note: **pressure $p$ is NOT in `loss_data`**—it is learned solely from the PDE momentum gradients $p_x, p_y$).
- `loss_pde = MSE(r_u, 0) + MSE(r_v, 0)` (plus `MSE(r_c, 0)` if in `"primitive"` mode).
- `loss_total = 1.0 * loss_data + 1.0 * loss_pde` (`boundary = 0.0`, `initial = 0.0`).

---

## 5. Adam & L-BFGS Training Process (`train.py`)

Why two optimizers?
- **Stage 1 — Adam (`5,000` epochs, `lr = 0.001`, `batch_size = 2500`):** Good at exploring from random weights and escaping early plateaus. In our runs, Adam stayed in a steady-wake plateau until ~epoch 3,000, then broke into oscillatory vortex shedding between epochs 3,000 and 3,500.
- **Stage 2 — Chunked Full-Dataset L-BFGS (`max_iter = 500`, `history_size = 50`, `strong_wolfe`):** A second-order quasi-Newton optimizer that uses curvature information to sharply refine the solution.
  - Because L-BFGS needs a **deterministic** objective, `train.py` uses all `5,000` training points and `5,000` fixed collocation points (`seed = cfg.seed + 10_000`).
  - To fit comfortably in 6 GB GPU VRAM, `compute_chunked_full_batch_loss()` splits data and collocation points into `2,500`-point chunks and weights each chunk by `chunk_size / total_samples` so gradients match the exact full-batch objective.

---

## 6. Leakage-Free Evaluation Using Reserved Snapshots

- `DataConfig.reserved_eval_snapshots = (0, 50, 100, 150, 199)` reserves 5 time snapshots across $t \in [0.0, 19.9]$ exclusively for testing.
- `sample_training_points()` computes `time_idx = all_indices % dataset.n_time` and removes all rows belonging to `(0, 50, 100, 150, 199)` before sampling `5,000` training points. This guarantees **0% temporal overlap** between training observations and evaluated snapshots.
- In `evaluate.py`, `evaluate_checkpoint()` restores `ModelConfig` and `PhysicsConfig` from `ckpt["config"]` (so evaluation still works even if `configs/fluid_flow.yaml` is later changed), computes `rel_l2_u`, `rel_l2_v`, and mean-centered `rel_l2_p_centered`, and saves a 3×3 plot (`wake_snapshot_{idx}_comparison.png`).

---

## 7. Checkpoint Saving & Resume Functionality

`train.py` saves checkpoints with `_save_checkpoint()`:
- **Periodic Adam checkpoints:** `pinn_cylinder_epoch_{epoch}.pt` every `checkpoint_interval` (`1000`) epochs.
- **Lowest training-loss checkpoint:** `pinn_cylinder_lowest_train_loss.pt`, updated whenever the **post-update** mini-batch loss improves (`best_train_loss`).
- **Final checkpoints:** `pinn_cylinder.pt` (full Adam + L-BFGS run) or `pinn_cylinder_lbfgs_finetuned.pt` (when run with `--lbfgs-only`).
- **Saved metadata:** `model_state_dict`, `lb`, `ub`, `config`, `epoch`, `best_train_loss`, `seed`, `rng_states` (Python, NumPy, CPU, CUDA), and `optimizer_state_dict` (only saved for Adam checkpoints—omitted after L-BFGS so stale Adam moments are never paired with L-BFGS weights).
- **Warm-start resume:** `--resume <path>` loads weights, epoch, `best_train_loss`, optimizer state (if Adam), and RNG states. Legacy checkpoints without `optimizer_state_dict` or `rng_states` are also supported.

---

## 8. How to Run Training, Evaluation, and Tests

Activate or call the project virtual environment `.venv\Scripts\python.exe` from `aerotwin-pinns-group38/`:

- **Run all 21 unit & physics tests:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v tests/test_fluid_flow.py
  ```
- **Run full training (Adam + chunked L-BFGS):**
  ```powershell
  .\.venv\Scripts\python.exe -m src.fluid_flow.train --config configs/fluid_flow.yaml
  ```
- **Resume Adam training from a checkpoint:**
  ```powershell
  .\.venv\Scripts\python.exe -m src.fluid_flow.train --config configs/fluid_flow.yaml --resume checkpoints/fluid_flow/pinn_cylinder_epoch_2000.pt
  ```
- **Run L-BFGS fine-tuning only from an Adam checkpoint:**
  ```powershell
  .\.venv\Scripts\python.exe -m src.fluid_flow.train --config configs/fluid_flow.yaml --lbfgs-only --resume checkpoints/fluid_flow/pinn_cylinder_lowest_train_loss.pt
  ```
- **Evaluate a checkpoint on a reserved snapshot (e.g., `100`):**
  ```powershell
  .\.venv\Scripts\python.exe -m src.fluid_flow.evaluate --config configs/fluid_flow.yaml --checkpoint checkpoints/fluid_flow/pinn_cylinder_lbfgs_finetuned.pt --snapshot 100
  ```

---

## 9. Important Results, Metrics, and Scientific Limitations

### Leakage-Free Benchmark Results (RTX 4050 Laptop GPU)
- **Runtime & Peak VRAM:**
  - Adam (`5,000` epochs): `734.01s` (`12m 14s`), `534.22 MB` VRAM, lowest mini-batch loss `0.007234` (epoch `4972`).
  - Chunked L-BFGS (`5,000` data + `5,000` collocation): `125.51s` (`2m 06s`), `267.47 MB` VRAM, final full-dataset loss `0.002324`.
- **Mean Relative $L_2$ Errors across Reserved Snapshots `(0, 50, 100, 150, 199)`:**
  - `u`: `0.0651` (Adam) → **`0.0395`** (L-BFGS)
  - `v`: `0.3094` (Adam) → **`0.1457`** (L-BFGS)
  - `p` (mean-centered): `0.3532` (Adam) → **`0.2499`** (L-BFGS)
- **Tests:** `21 passed in 19.56s`.

### Scientific Limitations
1. **Wake reconstruction, not forward CFD:** Uses sparse downstream velocity observations (`x ∈ [1, 8]`) rather than solving from cylinder surface BCs alone.
2. **BCs and ICs disabled:** `boundary = 0.0` and `initial = 0.0` in `configs/fluid_flow.yaml`, which is why edge snapshots `t = 0.0` and `t = 19.9` have higher errors than interior snapshots `t = 5, 10, 15`.
3. **Per-snapshot pressure centering:** Removes a constant offset per snapshot (`p - p.mean()`), which hides any slow temporal drift in the pressure constant.
4. **CUDA warm-start only:** `torch.use_deterministic_algorithms(True)` is not enabled, so CUDA resume is a warm-start rather than guaranteed bit-exact continuation.

---

## 10. 15 Likely Project-Review Questions & Simple Answers

1. **What problem does Module 4 solve?**  
   It reconstructs the 2D unsteady velocity `(u, v)` and unsupervised pressure `p` in the wake behind a circular cylinder at `Re = 100` using sparse velocity data and the Navier–Stokes equations.

2. **Why did you use a streamfunction $\psi$ instead of predicting $(u, v, p)$ directly?**  
   By setting $u = \partial\psi/\partial y$ and $v = -\partial\psi/\partial x$, the continuity equation $u_x + v_y = 0$ is satisfied automatically by calculus, so the network has one fewer PDE residual to balance.

3. **How is pressure $p$ learned if it is not in `loss_data`?**  
   Pressure appears in the momentum equations via $\partial p/\partial x$ and $\partial p/\partial y$. Once $(u, v)$ and their derivatives are constrained by data and physics, the PDE residuals force $\nabla p$ to match the flow field.

4. **Why do you mean-center pressure during evaluation?**  
   In incompressible flow, only $\nabla p$ enters the equations, so $p + C$ is equally valid for any constant $C$. Mean-centering both prediction and ground truth removes that arbitrary offset.

5. **Why does `CylinderPINN` normalize inputs to `[-1, 1]^3` inside `forward()`?**  
   Neural networks with `tanh` activations train much better when inputs are centered around `[-1, 1]`. Doing it inside `forward()` lets us pass physical `(x, y, t)` coordinates and still get derivatives in physical units from autograd.

6. **Why did you use both Adam and L-BFGS?**  
   Adam explores broadly and gets the network out of the early steady-wake plateau (~epoch 3,000–3,500), while second-order L-BFGS uses curvature to polish the solution—cutting mean `v` error from `30.94%` to `14.57%`.

7. **How does L-BFGS handle 5,000 data + 5,000 collocation points in 6 GB VRAM?**  
   `compute_chunked_full_batch_loss()` splits them into `2,500`-point chunks, weights each chunk by `chunk_size / total_samples`, and calls `.backward()` per chunk—keeping peak VRAM at `267.47 MB` while giving exact full-batch gradients.

8. **How do you prevent data leakage between training and evaluation?**  
   Snapshots `(0, 50, 100, 150, 199)` are listed in `reserved_eval_snapshots` and filtered out of `sample_training_points()` via `all_indices % n_time`, giving 0% temporal overlap.

9. **Why are errors higher at `t = 0.0` and `t = 19.9` than at `t = 5.0, 10.0, 15.0`?**  
   Snapshots `0` and `199` lie at the edges of the time domain, and no explicit initial condition (`t = 0`) loss is enforced (`initial = 0.0`).

10. **Why is `pinn_cylinder_lowest_train_loss.pt` named that instead of `best_val`?**  
    Because it tracks the lowest post-update mini-batch training loss (`0.007234` at epoch `4972`), not a held-out validation metric.

11. **Why don't you save Adam's `optimizer_state_dict` after L-BFGS runs?**  
    After L-BFGS updates the model weights, Adam's old momentum/variance buffers no longer match the current weights, so `train.py` omits `optimizer_state_dict` whenever `ran_lbfgs` is `True`.

12. **What happens if `configs/fluid_flow.yaml` is edited after a checkpoint was trained?**  
    `evaluate_checkpoint()` reads `ModelConfig` and `PhysicsConfig` from `ckpt["config"]` first, so evaluation still builds the exact matching architecture.

13. **How did you verify the Navier–Stokes autograd derivatives are mathematically bug-free?**  
    With two exact analytical solutions in `tests/test_fluid_flow.py`: steady Poiseuille flow and the unsteady, nonlinear 2D decaying Taylor–Green vortex (`atol = 1e-12` in `float64`).

14. **Can you resume training from an interrupted run?**  
    Yes. Passing `--resume <checkpoint>` restores model weights, epoch, `best_train_loss`, Adam optimizer state, and Python/NumPy/CPU/CUDA RNG states (serving as a warm-start on CUDA).

15. **Is this a complete forward CFD replacement?**  
    No. It is a **data-assimilated downstream wake reconstruction** PINN: it needs sparse wake velocity observations because cylinder no-slip, inlet/outlet BCs, and initial conditions have weight `0.0`.
